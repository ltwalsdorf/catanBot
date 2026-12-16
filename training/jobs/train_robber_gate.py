"""Fit a causal placement gate against a coarse gate and frozen duration reranker."""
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
from planning_robber_gate import ARCH,FEATURES,policy,vector
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

SOURCES=((18447000,36,"mixed","fit"),(18448000,30,"strict","fit"),
         (18449000,30,"mixed","held"),(18450000,24,"strict","held"))
PANELS=dict(screen=(18461000,108,"strong"),conservative=(18471000,108,"conservative"),
            mirror=(18481000,256,"mirror"),strong=(18491000,756,"strong"))
BASE=None
DURATION=None
FLOOR=.025
RIDGE=.12

def init(root,c,graph,duration):
    global BASE,DURATION
    BASE=c;DURATION=duration
    core.policy=policy
    core.init(root,c,graph)

def branch(start,move,p,tape):
    sim=snapshot(start)
    g=sim.game;g.dice=dice(tape)
    g.validate(move)
    sim.advance(move)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==p),g.score(p,True)-max(g.score(q,True) for q in range(4) if q!=p),g.turn]
        b,v=sim.decision();sim.advance(b.choose(v))
    raise RuntimeError("Unfinished continuation")

def probe(job):
    seed,i,p,mode,fold=job
    sim=Simulation(seed,core.seats_for(DURATION,seed,p,standard.ORDERS[i%6],mode=="strict"),resource_observers=True)
    g=sim.game;seen=0;picked=None
    rng=Random(seed*4+p+81871)
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        proposed=b.choose(v)
        a=proposed
        if v.seat==p and b.duration_info is not None:
            a,alt,_,_=b.duration_info
            if a!=alt:
                seen+=1
                if rng.randrange(seen)==0:
                    fork=snapshot(sim)
                    child=fork.bots[p]
                    child.duration=(child.duration[0],0.)
                    picked=(fork,a,alt,vector(b,v,b.duration_info),v.turn)
        sim.advance(a)
    assert g.winner is not None
    r=dict(seed=seed,order=i%6,seat=p,mode=mode,fold=fold,opportunities=seen)
    if picked:
        sim,a,b,x,t=picked
        tapes=[(seed*4+p)^m for m in (0x68672F2B,0xD3A7E9F7)]
        r.update(turn=t,anchor=a.args,alternative=b.args,features=x,
                 results=[[k,branch(sim,a,p,k),branch(sim,b,p,k)] for k in tapes])
    return r

def learn(rows,n):
    x=np.asarray([r["features"][:n] for r in rows])
    y=np.array([np.mean([(b[0]-a[0])+.018*(b[1]-a[1]) for _,a,b in r["results"]]) for r in rows])
    w=np.array([.7 if r["mode"]=="strict" else 1. for r in rows])
    scale=np.maximum(.13,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    reg=np.eye(n)*w.sum()*RIDGE
    reg[0,0]=.5
    weights=np.linalg.solve(z.T@(z*w[:,None])+reg,z.T@(w*y))/scale
    return [round(float(a),9) for a in weights]+[0.]*(len(FEATURES)-n)

def stats(rows,w):
    kept=rows if w is None else [r for r in rows if sum(x*y for x,y in zip(w,r["features"]))>FLOOR]
    return dict(cases=len(rows),selected=len(kept),cells=len({(r["seat"],r["order"]) for r in kept}),
        selected_nets=[sum(r["results"][i][2][0]-r["results"][i][1][0] for r in kept) for i in (0,1)],
        forward=[sum(r["results"][i][1][0]==0 and r["results"][i][2][0]==1 for r in kept) for i in (0,1)],
        backward=[sum(r["results"][i][1][0]==1 and r["results"][i][2][0]==0 for r in kept) for i in (0,1)])

def audit(cfgs,job):
    seed,i,p,mode=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    result={}
    for name,c in cfgs:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;counts=Counter();history=[]
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"duration_info",None)
                    counts["proofs"]+=1
                if getattr(b,"gate_info",None):
                    old,new,selected,gain=b.gate_info
                    assert a==(new if selected else old) and a in v.actions
                    counts.update(proposals=1,edits=int(selected))
                    history.append([v.turn,old.args,new.args,selected,gain])
            sim.advance(a)
        assert g.winner is not None
        result[name]=dict(won=int(g.winner==p),**counts,**summary(g,p),history=history)
    return [seed,i%6,p,mode,result]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    prev=Path("experiments/challengers/164/challenger-164-robber-duration.json").read_bytes()
    duration=json.loads(prev)["diagnostic_candidate"]
    meta=dict(experiment=165,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        parent_sha256=sha256(prev).hexdigest(),duration=duration,sources=SOURCES,panels=PANELS,features=FEATURES,
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"])
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph,duration)) as pool:
        jobs=[(start+i,i,f,m,fold) for start,n,m,fold in SOURCES for i in range(n) for f in range(4)]
        rows={(x["seed"],x["seat"]):x for x in r.get("source",[])}
        rem=[z for z in jobs if (z[0],z[2]) not in rows]
        for j,x in enumerate(pool.map(probe,rem,chunksize=2),1):
            rows[x["seed"],x["seat"]]=x
            if j%72==0:
                r["source"]=list(rows.values());save(a.output,r)
                print("Sources",len(rows),"/",len(jobs),flush=True)
        r["source"]=list(rows.values()); save(a.output,r)
        for _,n,m,f in SOURCES:
            nt=Counter((x["seat"],x["order"]) for x in rows.values() if (x["mode"],x["fold"])==(m,f))
            assert len(nt)==24 and set(nt.values())=={n//6}
        train=[x for x in rows.values() if x["fold"]=="fit" and "results" in x]
        held={m:[x for x in rows.values() if (x["fold"],x["mode"])==("held",m) and "results" in x] for m in ("mixed","strict")}
        assert len(train)>=100 and min(map(len,held.values()))>=60
        heads={}
        for label,n in (("full",len(FEATURES)),("coarse",4),("always",0)):
            w=learn(train,n) if n else None
            config={**duration,"architecture":ARCH,"robber_gate":dict(weights=w,floor=FLOOR)} if n else duration
            heads[label]=dict(cfg=config,held={m:stats(z,w) for m,z in held.items()})
        cand=heads["full"]["cfg"]
        r.update(heads=heads,diagnostic_candidate=cand,candidate=None)
        save(a.output,r)
        print("held",{k:x["held"] for k,x in heads.items()},flush=True)
        main=heads["full"]["held"]["mixed"]; strict=heads["full"]["held"]["strict"]
        worth=(all(x["selected"]>=16 and x["cells"]>=8 and min(x["selected_nets"])>=0 for x in (main,strict))
               and sum(main["selected_nets"])>=max(1,1+max(sum(heads[x]["held"]["mixed"]["selected_nets"]) for x in ("coarse","always"))))
        if worth:
            for name,(seed,n,mode) in PANELS.items():
                arms=[("candidate",cand),("incumbent",c)]
                if name in ("screen","conservative"):arms.append(("coarse",heads["coarse"]["cfg"]))
                k=name+"_raw"
                if k not in r:r[k]=core.run(pool,arms,seed,n,mode,name+"_partial",a.output,r)
                x=r[k];r[name]=core.describe({h:x[h] for h in ("candidate","incumbent")},seed,n)
                if "coarse" in x:r[name]["vs_coarse"]=paired(x["candidate"],x["coarse"])
                save(a.output,r)
                d=r[name]["paired"];incomplete=any(s["unfinished"] for s in r[name]["summary"].values())
                if name=="screen":r["screen_failed"]=(incomplete or d["gain"]<.015 or r[name]["vs_coarse"]["gain"]<=0)
                if name=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if name=="mirror" and (incomplete or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if name=="strong":
                    r["decision"]="promote" if not incomplete and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: held terminal fork gate did not beat controls with adequate coverage"
        r["audit"]={}
        labels=[("candidate",cand),("incumbent",c),("coarse",heads["coarse"]["cfg"]),("always",duration)]
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(18501000+100*j+i,i,f,mode) for i in range(12) for f in range(4)]
            rs=list(pool.map(partial(audit,labels),jobs,chunksize=2))
            calc={k:Counter() for k,_ in labels}
            for _,_,_,_,games in rs:
                for k,z in games.items():calc[k].update({t:y for t,y in z.items() if isinstance(y,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["proposals"],z["edits"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)

if __name__=="__main__":main()
