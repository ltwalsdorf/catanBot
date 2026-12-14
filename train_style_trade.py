"""Fit a public opponent-style mixture for trade versus a style-agnostic control."""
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
from planning_trade_memory import QuoteBook,features,BASE,COARSE
from planning_style_trade import ARCH,TYPES,TOKENS,WIDTH,PublicStyle,distribution,policy,vector
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PANELS=dict(fit_mixed=(19151000,24,"strong"),fit_strict=(19152000,18,"conservative"),
    screen=(19161000,108,"strong"),conservative=(19171000,108,"conservative"),
    mirror=(19181000,256,"mirror"),strong=(19191000,756,"strong"))
SCALES=(1.25,2.5)

def init(root,c,graph):
    core.policy=policy;core.init(root,c,graph)

def source(c,job):
    seed,i,p,mode,fold=job
    lineup=standard.ORDERS[i%6] if mode=="mixed" else ("incumbent",)*3
    labels=list(lineup);labels.insert(p,"incumbent")
    sim=Simulation(seed,core.seats_for(c,seed,p,lineup),resource_observers=True)
    g=sim.game;book=QuoteBook();styles=PublicStyle();rows=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        q=v.offer
        if q is not None and q.maker==p and q.target==v.seat and a.kind in ("accept","reject","counter"):
            obs=g.view(len(g.events),seat=p)
            enc=features(book,obs,v.seat,q.give,q.take,sim.bots[p].beliefs(v.seat))
            rows.append([v.turn,v.seat,enc[:COARSE],styles.vector(v.seat),int(a.kind=="accept")])
        n=len(g.events);sim.advance(a)
        events=[e for e in g.events[n:] if e.viewers is None]
        book.observe(events);styles.observe(events)
    assert g.winner is not None
    return [seed,i,p,mode,fold,labels,[styles.vector(s) for s in range(4)],rows]

def fit(rows):
    matrix=np.ones((len(TYPES),len(TOKENS)))*2.
    groups={k:[] for k in ("fit","held")}
    for s,i,p,mode,fold,labels,counts,quotes in rows:
        if mode=="mixed" and fold=="fit":
            for q,t in enumerate(labels):
                if q!=p:matrix[TYPES.index(t)]+=np.asarray(counts[q])
        groups[fold].extend((x,k,y,labels[q],mode) for turn,q,x,k,y in quotes)
    matrix=np.log(matrix/matrix.sum(axis=1,keepdims=True)).round(9)
    aa=groups["fit"];bb=groups["held"]
    assert len(aa)>400 and len(bb)>200
    w={};metrics={}
    for n,count in (("generic",BASE),("pooled",COARSE),("style",WIDTH)):
        u=np.array([vector(x,k,matrix)[:count] for x,k,*_ in aa])
        y=np.array([row[2] for row in aa])
        v=np.array([vector(x,k,matrix)[:count] for x,k,*_ in bb])
        h=np.array([row[2] for row in bb])
        weight=np.array([.6 if row[-1]=="mirror" else 1. for row in aa])
        damp=np.eye(count)*2.4;damp[0,0]=.1
        z=np.zeros(count)
        def sig(a):return 1/(1+np.exp(-np.clip(a,-30.,30.)))
        for _ in range(23):
            p=sig(u@z)
            z+=np.linalg.solve(u.T@((p*(1-p)*weight)[:,None]*u)+damp,u.T@(weight*(y-p))-damp@z)
        scores=sig(v@z)
        err=-(h*np.log(scores)+(1-h)*np.log1p(-scores))
        on=np.array([sum(row[1])>=6 for row in bb],dtype=bool)
        metrics[n]=dict(brier=float(np.mean((h-scores)**2)),logloss=float(np.mean(err)),
                        support_logloss=float(np.mean(err[on])))
        w[n]=[round(float(j),8) for j in z]+[0.]*(WIDTH-count)
    held_style=[(k,t) for x,k,y,t,mode in bb if mode=="mixed" and sum(k)>=6]
    hits=sum(TYPES[int(np.argmax(distribution(k,matrix)))]==t for k,t in held_style)
    types=Counter(t for k,t in held_style)
    return w,matrix.tolist(),dict(fit=len(aa),held=len(bb),held_accepts=sum(row[2] for row in bb),
        style_held_mixed=len(held_style),style_hits=int(hits),style_counts=dict(types),heads=metrics)

def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    result={}
    for label,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;t=Counter();trace=[];pending=None
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"style_info",None);t["proofs"]+=1
                info=getattr(b,"style_info",None)
                if info:
                    old,chosen,d=info
                    assert chosen==a
                    t["menus"]+=1
                    if a.kind=="offer" and a!=old:
                        g.validate(a);t["edits"]+=1
                        pending=(v.turn,a.args)
                        trace.append([v.turn,old.args,a.args,d])
            idx=len(g.events);sim.advance(a)
            if pending and g.turn==pending[0]:
                for e in g.events[idx:]:
                    if e.kind=="trade":
                        q,=e.data
                        if q.maker==p and (q.target,q.give,q.take)==pending[1]:
                            t["edited_deals_confirmed"]+=1
                            pending=None;break
        assert g.winner is not None
        result[label]=dict(won=int(g.winner==p),**t,**summary(g,p),trace=trace)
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
    meta=dict(experiment=172,objective=__doc__,incumbent=CONTROL,incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,tokens=TOKENS,types=TYPES,scales=SCALES)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(start+i,i,f,mode,fold) for start,n,mode,fold in (
                (19147000,24,"mixed","fit"),(19148000,12,"mirror","fit"),
                (19149000,18,"mixed","held"),(19150000,6,"mirror","held"))
                for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
        w,m,r["calibration"]=fit(r["source"])
        save(a.output,r)
        print("calibration",r["calibration"],flush=True)
        arms={f"{key}:{scale}":{**c,"architecture":ARCH,"style_trade":dict(
            style=m,weights=w[key],generic=w["generic"],scale=scale)}
              for key in ("style","pooled") for scale in SCALES}
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        x=sample("fit_mixed",{**arms,"incumbent":c})
        y=sample("fit_strict",{**arms,"incumbent":c})
        selection={str(s):{k:.75*paired(x[f"style:{s}"],x[k])["gain"]+
                            .25*paired(y[f"style:{s}"],y[k])["gain"]
                          for k in ("incumbent",f"pooled:{s}")} for s in SCALES}
        s=max(SCALES,key=lambda q:min(selection[str(q)].values()))
        cand,control=arms[f"style:{s}"],arms[f"pooled:{s}"]
        r.update(selection=selection,diagnostic_candidate=cand,pooled_control=control,candidate=None)
        save(a.output,r)
        print("selection",selection,flush=True)
        heads=r["calibration"]["heads"]
        if min(selection[str(s)].values())>0 and heads["style"]["support_logloss"]<heads["pooled"]["support_logloss"]:
            for name in ("screen","conservative","mirror","strong"):
                cfgs={"candidate":cand,"incumbent":c}
                if name in ("screen","conservative"):cfgs["control"]=control
                rows=sample(name,cfgs);seed,n,_=PANELS[name]
                r[name]=core.describe({h:rows[h] for h in ("candidate","incumbent")},seed,n)
                if "control" in rows:r[name]["vs_control"]=paired(rows["candidate"],rows["control"])
                save(a.output,r)
                d=r[name]["paired"];unfinished=any(z["unfinished"] for z in r[name]["summary"].values())
                if name=="screen":r["screen_failed"]=(unfinished or d["gain"]<.015 or r[name]["vs_control"]["gain"]<=0)
                if name=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if name=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if name=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: public styles missed held response or outcome thresholds"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,19201000+100*j+i,f) for i in range(12) for f in range(4)]
            rs=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rs:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"],z["edited_deals_confirmed"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
