"""Train a quote reranker on matched actual confirmations and their build consequences."""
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
from planning_trade_return import ARCH,FIELDS,WIDTH,adjust,make,policy
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

SCALES=(1.5,3.)
PANELS=dict(fit_mixed=(19251000,24,"strong"),fit_strict=(19252000,18,"conservative"),
    screen=(19261000,108,"strong"),conservative=(19271000,108,"conservative"),
    mirror=(19281000,256,"mirror"),strong=(19291000,756,"strong"))
TAPES=(0x5689ADD5,0x117027C3)

def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)

def read_trace(g,start,stamp,seat,action):
    p,give,take=action.args
    builds=[0,0,0,0];buys=[0,0,0,0];closed=0;exact=0;net=0
    for e in g.events[start:]:
        if e.kind=="turn":break
        if e.kind=="trade":
            q,=e.data
            if {q.maker,q.target}=={seat,p}:
                closed=1
                if q.maker==seat and (q.target,q.give,q.take)==(p,give,take):exact=1
                delta=sum(q.take)-sum(q.give)
                net+=delta if q.maker==seat else -delta
        elif e.kind=="build" and e.data[1] in ("city","settlement"):
            builds[e.data[0]]+=1
        elif e.kind=="buy":buys[e.data[0]]+=1
    return [closed,exact,net,builds[seat],buys[seat],stamp]

def branch(sim,act,seed,p):
    s=snapshot(sim)
    g=s.game;start=g.turn;event=len(g.events);target=act.args[0]
    g.dice=dice(seed)
    s.game.validate(act);s.advance(act)
    near=None
    pre=(g.score(p,False),g.score(target,False))
    for _ in range(20000):
        if near is None and (g.turn>=start+4 or g.winner is not None):
            now=(g.score(p,False),g.score(target,False))
            near=read_trace(g,event,start,p,act)[:5]+[now[0]-pre[0],now[1]-pre[1]]
        if g.winner is not None:return near+[int(g.winner==p),int(g.winner==target),g.turn]
        bot,v=s.decision();s.advance(bot.choose(v))
    raise RuntimeError("Unfinished trade fork")

def source(c,job):
    seed,i,p,fold,strict=job
    bots=core.seats_for(c,seed,p,standard.ORDERS[i%6],strict)
    bots[p]=make(seed*4+p,p,{**c,"trade_return":{"weights":[0.]*WIDTH,"scale":0}},True)
    s=Simulation(seed,bots,resource_observers=True);g=s.game
    rng=Random(seed*4+p+55);found=None;count=0
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision();a=b.choose(v)
        if v.seat==p and b.return_info:
            menu={a2:(sc,x) for sc,a2,x in reversed(b.menu)}
            alts=[k for k in menu if k!=a]
            if alts:
                count+=1
                if rng.randrange(count)==0:
                    # Explore near-ranked alternatives; no response or outcome
                    # information is used when sampling a quote.
                    alt=rng.choice(alts)
                    found=(snapshot(s),a,alt,menu[a],menu[alt],v.turn)
        s.advance(a)
    assert g.winner is not None
    case=None
    if found:
        ss,a,b,anchor,other,turn=found
        tapes=[(seed*4+p)^m for m in TAPES]
        case=dict(turn=turn,anchor=[a.args,*anchor],other=[b.args,*other],
                  tapes=[[t,branch(ss,a,t,p),branch(ss,b,t,p)] for t in tapes])
    return dict(seed=seed,focal=p,fold=fold,strict=strict,exposures=count,case=case,won=g.winner==p)

def reward(a,head):
    closed,exact,net,same_build,buy,own,rival,win,rival_win,_=a
    if head=="closure":return closed
    # Credit realized economy across the first lap and rank the same
    # continuation by actual win. A refusal may preserve bank/build options.
    return (win-.28*rival_win+.30*own-.24*rival+.12*same_build+.035*buy+.045*net)

def fit(rs):
    models={};metrics={};data={}
    for fold in ("fit","held"):
        rows=[r for r in rs if r["fold"]==fold and r["case"]]
        data[fold]=rows
    u=np.array([np.array(r["case"]["other"][2])-r["case"]["anchor"][2] for r in data["fit"]])
    assert len(u)>=16 and len(data["held"])>=10
    for head in ("closure","return"):
        ys=lambda rows:np.array([np.mean([reward(b,head)-reward(a,head) for _,a,b in r["case"]["tapes"]]) for r in rows])
        y=ys(data["fit"]);reg=np.eye(WIDTH)*2.5
        # Fit quote differences within precisely matched public state.
        w=np.linalg.solve(u.T@u+reg,u.T@y)
        models[head]=w.round(8).tolist()
        x=np.array([np.array(r["case"]["other"][2])-r["case"]["anchor"][2] for r in data["held"]])
        pred=x@w
        h=ys(data["held"])
        metrics[head]=dict(held_mse=float(np.mean((h-pred)**2)),zero_mse=float(np.mean(h*h)),
            selected=[int(np.count_nonzero(pred>.03)),float(np.sum(h[pred>.03]))])
        for s in SCALES:
            chosen=[r["case"] for r,z in zip(data["held"],pred) if adjust(r["case"]["other"][1],
                     w,r["case"]["other"][2],s,sum(w*r["case"]["anchor"][2]))>r["case"]["anchor"][1]]
            metrics[head][str(s)]=dict(flips=len(chosen),terminal_tapes=[
                sum(q["tapes"][k][2][7]-q["tapes"][k][1][7] for q in chosen) for k in range(2)],
                near_point_delta=sum(b[5]-a[5] for q in chosen for t,a,b in q["tapes"]),
                rival_point_delta=sum(b[6]-a[6] for q in chosen for t,a,b in q["tapes"]),
                net_delta=sum(b[2]-a[2] for q in chosen for t,a,b in q["tapes"]))
    counts={fold:len(z) for fold,z in data.items()}
    totals=Counter()
    for row in (r for r in rs if r["case"]):
        for _,a,b in row["case"]["tapes"]:
            for side,z in (("anchor",a),("other",b)):
                totals.update({side+"_"+k:int(z[i]) for i,k in enumerate(("closed","exact","net","build","buy","own","rival","win","rival_win"))})
    return models,dict(samples=counts,heads=metrics,source_totals=dict(totals))

def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    res={}
    for key,c in arms:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game; trace=[];pending=None;edits=menus=closed=exact=0
        for _ in range(20000):
            if g.winner is not None:break
            bot,v=sim.decision();a=bot.choose(v)
            if v.seat==p and getattr(bot,"return_info",None):
                original,new=bot.return_info
                assert new==a and a.kind=="offer" and not bot.last_certificate and not bot.last_winning_quote
                menus+=1
                if original!=a:
                    g.validate(a);edits+=1
                    trace.append([v.turn,original.args,new.args]);pending=(len(g.events),v.turn,a)
            start=len(g.events);sim.advance(a)
            if pending and g.turn!=pending[1]:
                end,t,act=pending
                r=read_trace(g,end,t,p,act)
                closed+=r[0];exact+=r[1];pending=None
        assert g.winner is not None
        if pending:
            end,t,act=pending;r=read_trace(g,end,t,p,act);closed+=r[0];exact+=r[1]
        res[key]=dict(won=int(g.winner==p),menus=menus,edits=edits,edited_closed=closed,edited_exact=exact,
                      trace=trace,**summary(g,p))
    return [seed,i%6,p,mode,res]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=173,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,features=FIELDS,tape_masks=TAPES,scales=SCALES)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(start+i,i,f,fold,strict) for start,n,fold,strict in (
                (19247000,28,"fit",False),(19247500,14,"fit",True),
                (19249000,20,"held",False),(19249500,10,"held",True))
                for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
            save(a.output,r)
        w,r["causal_fit"]=fit(r["source"])
        save(a.output,r);print("fit",r["causal_fit"],flush=True)
        arms={f"{key}:{s}":{**c,"architecture":ARCH,"trade_return":{"weights":w[key],"scale":s}}
              for key in ("closure","return") for s in SCALES}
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
                       for k in ("incumbent",f"closure:{s}")} for s in SCALES}
        s=max(SCALES,key=lambda z:min(sel[str(z)].values()))
        cand,control=arms[f"return:{s}"],arms[f"closure:{s}"]
        r.update(selection=sel,diagnostic_candidate=cand,closure_control=control,candidate=None)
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
        else:r["decision"]="reject: return head did not beat both fit controls"
        audit_results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,19301000+100*j+i,f) for i in range(12) for f in range(4)]
            rr=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rr:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            audit_results[mode]=dict(rows=rr,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"],z["edited_exact"]] for k,z in calc.items()},flush=True)
        r["audit"]=audit_results
    save(a.output,r);print(r["decision"],flush=True)
if __name__=="__main__":main()
