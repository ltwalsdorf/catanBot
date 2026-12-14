"""Compare same-partner price changes and a legal no-negotiation action."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from subprocess import check_output
import json
import numpy as np
from audit_port_bridge import summary
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_price_ladder import ARCH,WIDTH,make,policy
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

MARGINS=(.035,.075)
PANELS=dict(fit_mixed=(19351000,24,"strong"),fit_strict=(19352000,18,"conservative"),
    screen=(19361000,108,"strong"),conservative=(19371000,108,"conservative"),
    mirror=(19381000,256,"mirror"),strong=(19391000,756,"strong"))
TAPES=(0x5689ADD5,0x117027C3)

def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)

def direct(events,focal,original):
    # Caller starts at the event boundary for precisely one original offer.
    # Stop at the first resolution; do not credit a later same-turn deal.
    if original.kind!="offer":return [0,0,0]
    p,g,t=original.args
    for e in events:
        if e.kind=="trade":
            q,=e.data
            assert {q.maker,q.target}=={focal,p}
            n=sum(q.take)-sum(q.give)
            return [1,int(q.maker==focal and (q.target,q.give,q.take)==(p,g,t)),n if q.maker==focal else -n]
        if e.kind in ("reject","cancel","turn"):
            return [0,0,0]
    return [0,0,0]

def branch(sim,act,seed,p,target):
    s=snapshot(sim)
    g=s.game;start=g.turn;event=len(g.events)
    scores=[g.score(q,False) for q in range(4)]
    g.dice=dice(seed)
    s.game.validate(act);s.advance(act)
    near=None
    for _ in range(20000):
        if near is None and (g.turn>=start+4 or g.winner is not None):
            now=[g.score(q,False)-scores[q] for q in range(4)]
            later=list(g.events[event:])
            if act.kind=="offer":
                end=next((i+1 for i,e in enumerate(later) if e.kind in ("trade","reject","cancel","turn")),len(later))
            else:end=0
            other=sum(e.kind=="trade" and p in (e.data[0].maker,e.data[0].target) for e in later[end:])
            near=direct(later,p,act)+[now[p],now[target],other]
        if g.winner is not None:return near+[int(g.winner==p),int(g.winner==target),g.turn]
        bot,v=s.decision();s.advance(bot.choose(v))
    raise RuntimeError("Unfinished price fork")

def source(c,job):
    seed,i,p,fold,strict=job
    bots=core.seats_for(c,seed,p,standard.ORDERS[i%6],strict)
    bots[p]=make(seed*4+p,p,{**c,"price_ladder":{"weights":[0.]*WIDTH,"margin":0,"skip":True}},True)
    s=Simulation(seed,bots,resource_observers=True);g=s.game
    rng=Random(seed*4+p+41);found=None;count=0
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision();a=b.choose(v)
        if v.seat==p and b.ladder_info:
            assert b.ladder_info==(a,a)
            alts=[z for z in b.ladder_menu if z[0].kind=="offer"]
            no=next((z for z in b.ladder_menu if z[0].kind!="offer"),None)
            if alts and no:
                count+=1
                if rng.randrange(count)==0:
                    found=(snapshot(s),a,rng.choice(alts),no,v.turn)
        s.advance(a)
    assert g.winner is not None
    case=None
    if found:
        ss,a,(b,bx),(no,nx),turn=found
        target=a.args[0];assert b.args[0]==target and b.args[1]==a.args[1]
        tapes=[(seed*4+p)^m for m in TAPES]
        case=dict(turn=turn,anchor=a.args,price=[b.args,bx],skip=[[no.kind,no.args],nx],
                  tapes=[[t,branch(ss,a,t,p,target),branch(ss,b,t,p,target),branch(ss,no,t,p,target)] for t in tapes])
    return dict(seed=seed,focal=p,fold=fold,strict=strict,exposures=count,case=case,won=g.winner==p)

def reward(a,head):
    closed,exact,net,own,rival,later,win,rival_win,_=a
    if head=="wins":return win
    # Opponent penalties always refer to the exact same player across arms.
    return win-.16*rival_win+.25*own-.23*rival+.035*net

def fit(rs):
    models={};metrics={};data={}
    for fold in ("fit","held"):
        data[fold]=[r["case"] for r in rs if r["fold"]==fold and r["case"]]
    u=np.array([r[k][1] for r in data["fit"] for k in ("price","skip")])
    assert len(u)>=32 and len(data["held"])>=12
    x=np.array([r[k][1] for r in data["held"] for k in ("price","skip")])
    for head in ("wins","return"):
        ys=lambda rows:np.array([np.mean([reward(t[i],head)-reward(t[1],head) for t in r["tapes"]])
                                 for r in rows for i in (2,3)])
        y=ys(data["fit"]);h=ys(data["held"])
        w=np.linalg.solve(u.T@u+np.eye(WIDTH)*3.,u.T@y)
        models[head]=w.round(8).tolist()
        pred=x@w
        metrics[head]=dict(held_mse=float(np.mean((h-pred)**2)),zero_mse=float(np.mean(h*h)))
        for m in MARGINS:
            chosen=[]
            counts=Counter()
            for i,r in enumerate(data["held"]):
                b,n=pred[2*i:2*i+2]
                if max(b,n)<=m+(0.04 if n>b else 0.):continue
                j=3 if n>b else 2
                counts["skip" if j==3 else "price"]+=1
                chosen.append((r,j))
            metrics[head][str(m)]=dict(changes=dict(counts),paired_win=[int(sum(q["tapes"][k][j][6]-q["tapes"][k][1][6]
                for q,j in chosen)) for k in range(2)],net_delta=int(sum(t[j][2]-t[1][2] for q,j in chosen for t in q["tapes"])))
    sums={k:Counter() for k in ("anchor","price","skip")}
    for r in rs:
        if not r["case"]:continue
        for tape in r["case"]["tapes"]:
            for j,k in enumerate(sums,1):
                sums[k].update(dict(zip(("direct","exact","net","focal_points","partner_points","later","win","partner_win"),tape[j])))
    return models,dict(samples={k:len(v) for k,v in data.items()},heads=metrics,source_totals={k:dict(v) for k,v in sums.items()})

def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    res={}
    for key,c in arms:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;trace=[];pending=None;t=Counter()
        for _ in range(20000):
            if g.winner is not None:break
            bot,v=sim.decision();a=bot.choose(v)
            if v.seat==p and getattr(bot,"ladder_info",None):
                original,new=bot.ladder_info
                assert new==a and not bot.last_certificate and not bot.last_winning_quote
                t["menus"]+=1
                if original!=a:
                    g.validate(a);t["edits"]+=1
                    trace.append([v.turn,original.args,a.kind,a.args])
                    if a.kind=="offer":
                        assert original.args[:2]==a.args[:2] and pending is None
                        pending=(len(g.events),a)
                        t["higher" if sum(a.args[2])>sum(original.args[2]) else "lower"]+=1
                    else:t["skips"]+=1
            sim.advance(a)
            if pending and g.offer is None:
                start,act=pending
                z=direct(g.events[start:],p,act)
                t.update(direct_closed=z[0],direct_exact=z[1],direct_net=z[2]);pending=None
        assert g.winner is not None and pending is None
        res[key]=dict(won=int(g.winner==p),trace=trace,**t,**summary(g,p))
    return [seed,i%6,p,mode,res]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=174,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,feature_width=WIDTH,tape_masks=TAPES,margins=MARGINS)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(start+i,i,f,fold,strict) for start,n,fold,strict in (
                (19347000,28,"fit",False),(19347500,14,"fit",True),
                (19349000,20,"held",False),(19349500,10,"held",True))
                for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
            save(a.output,r)
        w,r["causal_fit"]=fit(r["source"])
        save(a.output,r);print("fit",r["causal_fit"],flush=True)
        arms={f"{key}:{s}":{**c,"architecture":ARCH,"price_ladder":{"weights":w[key],"margin":s,"skip":True}}
              for key in ("wins","return") for s in MARGINS}
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        x=sample("fit_mixed",{**arms,"incumbent":c});y=sample("fit_strict",{**arms,"incumbent":c})
        sel={str(s):{k:.75*paired(x[f"return:{s}"],x[k])["gain"]+
                       .25*paired(y[f"return:{s}"],y[k])["gain"]
                       for k in ("incumbent",f"wins:{s}")} for s in MARGINS}
        s=max(MARGINS,key=lambda z:min(sel[str(z)].values()))
        cand,control=arms[f"return:{s}"],arms[f"wins:{s}"]
        r.update(selection=sel,diagnostic_candidate=cand,wins_control=control,candidate=None)
        save(a.output,r);print("selection",sel,flush=True)
        if min(sel[str(s)].values())>0:
            for name in ("screen","conservative","mirror","strong"):
                cfg={"candidate":cand,"incumbent":c}
                if name in ("screen","conservative"):cfg["control"]=control
                rows=sample(name,cfg);seed,n,_=PANELS[name]
                r[name]=core.describe({k:rows[k] for k in ("candidate","incumbent")},seed,n)
                if "control" in rows:r[name]["vs_control"]=paired(rows["candidate"],rows["control"])
                save(a.output,r)
                d=r[name]["paired"];unfinished=any(z["unfinished"] for z in r[name]["summary"].values())
                if name=="screen":r["screen_failed"]=unfinished or d["gain"]<.015
                if name=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if name=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if name=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: price ladder did not beat both fit controls"
        audit_results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,19401000+100*j+i,f) for i in range(12) for f in range(4)]
            rr=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rr:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            audit_results[mode]=dict(rows=rr,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z.get("menus",0),z.get("edits",0),z.get("direct_exact",0)] for k,z in calc.items()},flush=True)
        r["audit"]=audit_results
    save(a.output,r);print(r["decision"],flush=True)
if __name__=="__main__":main()
