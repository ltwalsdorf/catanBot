"""Fit recent exact-term trade willingness and compare a price-only ablation."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
import numpy as np

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_trade_memory import ARCH,FIELDS,BASE,COARSE,policy,features,QuoteBook
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PANELS=dict(fit_mixed=(18551000,24,"strong"),fit_strict=(18552000,18,"conservative"),
    screen=(18561000,108,"strong"),conservative=(18571000,108,"conservative"),
    mirror=(18581000,256,"mirror"),strong=(18591000,756,"strong"))

def init(root,c,graph):
    core.policy=policy;core.init(root,c,graph)

def source(c,job):
    s,i,p,mirror,fold=job
    lineup=("incumbent",)*3 if mirror else standard.ORDERS[i%6]
    sim=Simulation(s,core.seats_for(c,s,p,lineup),resource_observers=True)
    g=sim.game;book=QuoteBook();rows=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        q=v.offer
        if q is not None and q.maker==p and q.target==v.seat and a.kind in ("accept","reject","counter"):
            obs=g.view(len(g.events),seat=p)
            x=features(book,obs,v.seat,q.give,q.take,sim.bots[p].beliefs(v.seat))
            rows.append([v.turn,v.seat,x,int(a.kind=="accept"),a.kind])
        n=len(g.events);sim.advance(a)
        book.observe(e for e in g.events[n:] if e.viewers is None)
    assert g.winner is not None
    return [s,i,p,mirror,fold,rows]

def train(rows):
    tr=[x for _,_,_,_,fold,z in rows if fold=="fit" for x in z]
    te=[x for _,_,_,_,fold,z in rows if fold=="held" for x in z]
    assert len(tr)>400 and len(te)>150 and sum(x[3] for x in te)>20
    sigmoid=lambda z:1/(1+np.exp(-np.clip(z,-30.,30.)))
    weights={};stats={}
    for name,n in (("generic",BASE),("price",COARSE),("terms",len(FIELDS))):
        x=np.array([r[2][:n] for r in tr]);y=np.array([r[3] for r in tr])
        z=np.array([r[2][:n] for r in te]);h=np.array([r[3] for r in te])
        penalty=np.eye(n)*1.45;penalty[0,0]=.1
        b=np.zeros(n)
        for _ in range(24):
            p=sigmoid(x@b)
            b+=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+penalty,x.T@(y-p)-penalty@b)
        pred=sigmoid(z@b)
        has=np.array([r[2][12]>0 for r in te],dtype=bool)
        losses=-(h*np.log(pred)+(1-h)*np.log1p(-pred))
        weights[name]=[round(float(i),8) for i in b]+[0.]*(len(FIELDS)-n)
        stats[name]=dict(brier=float(np.mean((pred-h)**2)),
                         logloss=float(np.mean(losses)),
                         terms_support_logloss=float(np.mean(losses[has])) if has.any() else None)
    return weights,dict(train=len(tr),held=len(te),held_accepts=int(sum(x[3] for x in te)),
        held_history_support=sum(x[2][8]>0 for x in te),held_terms_support=sum(x[2][12]>0 for x in te),arms=stats)

def audit(cfgs,job):
    seed,i,p,mode=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    outcomes={}
    for n,c in cfgs:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;counts=Counter();changed=[];waiting=None
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"memory_info",None)
                    counts["protected"]+=1
                if getattr(b,"memory_info",None):
                    base,actual,signal=b.memory_info
                    assert a==actual
                    counts["menus"]+=1
                    if a.kind=="offer" and a!=base:
                        g.validate(a);counts["edits"]+=1
                        waiting=(v.turn,a.args)
                        changed.append([v.turn,base.args,a.args,signal])
            idx=len(g.events);sim.advance(a)
            if waiting and g.turn==waiting[0]:
                for e in g.events[idx:]:
                    if e.kind=="trade":
                        q,=e.data
                        if q.maker==p and (q.target,q.give,q.take)==waiting[1]:
                            counts["edited_quotes_confirmed"]+=1
                            waiting=None;break
        assert g.winner is not None
        outcomes[n]=dict(won=int(g.winner==p),**counts,**summary(g,p),changed=changed)
    return [seed,i%6,p,mode,outcomes]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=166,objective=__doc__,incumbent=CONTROL,incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,fields=FIELDS)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(start+i,i,f,mirror,fold) for start,n,mirror,fold in (
                   (18547000,24,False,"fit"),(18548000,12,True,"fit"),
                   (18549000,18,False,"held"),(18550000,6,True,"held"))
                   for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
        w,r["calibration"]=train(r["source"]);r["weights"]=w
        save(a.output,r)
        print("calibration",r["calibration"],flush=True)
        def cfg(k,s):
            return {**c,"architecture":ARCH,"trade_memory":{"weights":w[k],"generic":w["generic"],"scale":s}}
        grid={f"{k}:{s}":cfg(k,s) for k in ("terms","price") for s in (1.0,2.5)}
        def sample(k,models):
            seed,n,mode=PANELS[k]; key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        mixed=sample("fit_mixed",{**grid,"incumbent":c})
        strict=sample("fit_strict",{**grid,"incumbent":c})
        fit={k:.75*paired(mixed[k],mixed["incumbent"])["gain"]+
               .25*paired(strict[k],strict["incumbent"])["gain"] for k in grid}
        k=max((k for k in grid if k.startswith("terms:")),key=fit.get)
        h=k.replace("terms:","price:")
        cand,control=grid[k],grid[h]
        r.update(selection=fit,chosen=k,matched_control=h,diagnostic_candidate=cand,price_control=control,candidate=None)
        save(a.output,r)
        stats=r["calibration"]["arms"]
        print("selection",fit,flush=True)
        ok=(fit[k]>0 and fit[k]>fit[h] and r["calibration"]["held_terms_support"]>=50
            and stats["terms"]["terms_support_logloss"]<stats["price"]["terms_support_logloss"])
        if ok:
            for name in ("screen","conservative","mirror","strong"):
                seed,n,mode=PANELS[name]
                arms={"candidate":cand,"incumbent":c}
                if name in ("screen","conservative"):arms["control"]=control
                x=sample(name,arms)
                r[name]=core.describe({h:x[h] for h in ("candidate","incumbent")},seed,n)
                if "control" in x:r[name]["vs_control"]=paired(x["candidate"],x["control"])
                save(a.output,r)
                d=r[name]["paired"];unfinished=any(x["unfinished"] for x in r[name]["summary"].values())
                if name=="screen":r["screen_failed"]=(unfinished or d["gain"]<.015 or r[name]["vs_control"]["gain"]<=0)
                if name=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if name=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if name=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: exact-term memory did not improve matched held prediction and fit"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(18601000+100*j+i,i,f,mode) for i in range(12) for f in range(4)]
            rs=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rs:
                for k,z in g.items():calc[k].update({key:value for key,value in z.items() if isinstance(value,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"],z["edited_quotes_confirmed"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)

if __name__=="__main__":main()
