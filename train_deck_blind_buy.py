"""Learn elective purchases from matched reshuffled decks versus exact-order labels."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from subprocess import check_output
import numpy as np

from audit_port_bridge import summary
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_deck_blind_buy import ARCH,BUY,CONTEXTS,choose_pair,policy,selection
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

SOURCES=((19047000,24,"mixed","fit"),(19048000,18,"strict","fit"),
         (19049000,24,"mixed","held"),(19050000,18,"strict","held"))
PANELS=dict(screen=(19061000,108,"strong"),conservative=(19071000,108,"conservative"),
            mirror=(19081000,256,"mirror"),strong=(19091000,756,"strong"))
FLOOR=.030
ALPHA=.14

def init(root,c,g):
    core.policy=policy;core.init(root,c,g)

def continuation(start,a,p,tape,deck):
    sim=snapshot(start)
    g=sim.game
    assert Counter(g.deck)==Counter(deck)
    g.deck=list(deck)
    g.dice=dice(tape)
    g.validate(a);sim.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==p),g.score(p,True)-max(g.score(q,True) for q in range(4) if q!=p),g.turn]
        b,v=sim.decision();sim.advance(b.choose(v))
    raise RuntimeError("Unfinished purchase continuation")

def source(job):
    seed,i,p,mode,fold=job
    c=core._INCUMBENT
    sim=Simulation(seed,core.seats_for(c,seed,p,standard.ORDERS[i%6],mode=="strict"),resource_observers=True)
    g=sim.game;case=None;seen=set();count=0
    rng=Random(seed*4+p+174151)
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        lock=bool(getattr(b,"cert_queue",()) and b.cert_turn==v.turn and b.cert_queue[0] in v.actions)
        a=b.choose(v)
        if v.seat==p and v.turn not in seen:
            pair=choose_pair(b,v,a,lock)
            if pair is not None:
                alt,x=pair
                seen.add(v.turn);count+=1
                if rng.randrange(count)==0:case=(snapshot(sim),a,alt,x,v.turn)
        sim.advance(a)
    assert g.winner is not None
    r=dict(seed=seed,order=i%6,seat=p,mode=mode,fold=fold,opportunities=count)
    if case:
        sim,a,alt,x,t=case
        exact=tuple(sim.game.deck)
        data=[]
        for j,key in enumerate((0x6449F991,0x5D81BCE3)):
            tape=(seed*4+p)^key
            dr=tape^0x114C26FF
            # Conditional deck multiset is used only for labels, not observations.
            # Both actions share one common uniformly permuted hidden suffix.
            order=sorted(exact)
            Random(dr).shuffle(order)
            row=dict(dice=tape,shuffle=dr,first_changed=bool(exact and order[-1]!=exact[-1]),
                     permuted=[continuation(sim,m,p,tape,order) for m in (BUY,alt)])
            if fold=="fit":row["fixed"]=[continuation(sim,m,p,tape,exact) for m in (BUY,alt)]
            data.append(row)
        r.update(turn=t,anchor=a.kind,alt=[alt.kind,alt.args],features=x,results=data)
    return r

def learn(rows,mode):
    x=np.array([r["features"] for r in rows])
    y=np.array([np.mean([(v[mode][0][0]-v[mode][1][0])+.018*(v[mode][0][1]-v[mode][1][1])
                          for v in r["results"]]) for r in rows])
    w=np.array([.8 if r["mode"]=="strict" else 1. for r in rows])
    scale=np.maximum(.16,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    cost=np.eye(z.shape[1])*w.sum()*ALPHA;cost[0,0]=.7
    head=np.linalg.solve(z.T@(z*w[:,None])+cost,z.T@(w*y))/scale
    return [round(float(i),8) for i in head]

def stats(rows,w):
    net=[0,0]; moves=Counter();cells=set();err=[]
    for r in rows:
        sign,y=selection(w,r["features"],FLOOR)
        anchor=1 if r["anchor"]=="buy" else -1
        err.append((y-np.mean([x["permuted"][0][0]-x["permuted"][1][0] for x in r["results"]]))**2)
        if not sign or sign==anchor:continue
        edits=(r["anchor"],"buy" if sign==1 else r["alt"][0])
        moves[":".join(edits)]+=1
        cells.add((r["seat"],r["order"]))
        for j,tape in enumerate(r["results"]):
            net[j]+=sign*(tape["permuted"][0][0]-tape["permuted"][1][0])
    return dict(cases=len(rows),selected=sum(moves.values()),edits=dict(moves),
        selected_nets=net,cells=len(cells),mse=float(np.mean(err)))

def audit(arms,job):
    seed,i,p,mode=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    results={}
    for n,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,lineup,mode=="strict"),resource_observers=True)
        t=Counter();rows=[];g=sim.game
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"deck_info",None);t["protected"]+=1
                info=getattr(b,"deck_info",None)
                if info:
                    old,chosen,value=info
                    assert chosen==a and a in v.actions
                    t.update(menus=1,edits=int(old!=a))
                    if old!=a:rows.append([v.turn,old.kind,old.args,a.kind,a.args,value])
            sim.advance(a)
        assert g.winner is not None
        results[n]=dict(won=int(g.winner==p),**t,**summary(g,p),trace=rows)
    return [seed,i%6,p,mode,results]

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--pages",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--workers",default=7,type=int)
    a=parser.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=171,objective=__doc__,incumbent=CONTROL,incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,sources=SOURCES,features=CONTEXTS)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        jobs=[(start+i,i,p,m,f) for start,n,m,f in SOURCES for i in range(n) for p in range(4)]
        rows={(x["seed"],x["seat"]):x for x in r.get("source",[])}
        rem=[z for z in jobs if (z[0],z[2]) not in rows]
        for j,x in enumerate(pool.map(source,rem,chunksize=2),1):
            rows[x["seed"],x["seat"]]=x
            if j%48==0:
                r["source"]=list(rows.values());save(a.output,r)
                print("sources",len(rows),"/",len(jobs),flush=True)
        r["source"]=list(rows.values());save(a.output,r)
        fit=[x for x in rows.values() if x["fold"]=="fit" and "results" in x]
        held={m:[x for x in rows.values() if (x["fold"],x["mode"])==("held",m) and "results" in x] for m in ("mixed","strict")}
        assert len(fit)>=90 and min(map(len,held.values()))>=40
        heads={}
        for label in ("permuted","fixed"):
            w=learn(fit,label)
            cfg={**c,"architecture":ARCH,"deck_blind_buy":dict(weights=w,floor=FLOOR)}
            heads[label]=dict(cfg=cfg,held={m:stats(z,w) for m,z in held.items()})
        cand,control=heads["permuted"]["cfg"],heads["fixed"]["cfg"]
        r.update(heads=heads,diagnostic_candidate=cand,candidate=None)
        save(a.output,r)
        print("held", {k:v["held"] for k,v in heads.items()},flush=True)
        pm,ps=heads["permuted"]["held"]["mixed"],heads["permuted"]["held"]["strict"]
        cm=heads["fixed"]["held"]["mixed"]
        eligible=(all(z["selected"]>=12 and z["cells"]>=7 and min(z["selected_nets"])>=0 for z in (pm,ps))
                  and sum(pm["selected_nets"])>=max(1,sum(cm["selected_nets"])+1))
        if eligible:
            for k,(seed,n,mode) in PANELS.items():
                arms=[("candidate",cand),("incumbent",c)]
                if k in ("screen","conservative"):arms.append(("control",control))
                key=k+"_raw"
                if key not in r:r[key]=core.run(pool,arms,seed,n,mode,k+"_partial",a.output,r)
                x=r[key];r[k]=core.describe({h:x[h] for h in ("candidate","incumbent")},seed,n)
                if "control" in x:r[k]["vs_control"]=paired(x["candidate"],x["control"])
                save(a.output,r)
                d=r[k]["paired"]; unfinished=any(z["unfinished"] for z in r[k]["summary"].values())
                if k=="screen":r["screen_failed"]=(unfinished or d["gain"]<.015 or r[k]["vs_control"]["gain"]<=0)
                if k=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if k=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if k=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: held permuted-deck counterfactuals missed matched support or effects"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(19101000+100*j+i,i,p,mode) for i in range(12) for p in range(4)]
            arms=[("candidate",cand),("incumbent",c),("control",control)]
            rs=list(pool.map(partial(audit,arms),jobs,chunksize=2))
            calc={k:Counter() for k,_ in arms}
            for _,_,_,_,g in rs:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
