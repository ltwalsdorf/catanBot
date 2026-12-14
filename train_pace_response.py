"""Learn public per-seat point pace, then compare adaptive buys with a coarse forecast."""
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
from planning_pace_response import ARCH,COARSE,FIELDS,PROFILES,policy,vector
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PANELS=dict(fit_mixed=(18851000,30,"strong"),fit_strict=(18852000,18,"conservative"),
    screen=(18861000,108,"strong"),conservative=(18871000,108,"conservative"),
    mirror=(18881000,256,"mirror"),strong=(18891000,756,"strong"))
SCALE=2.7

def init(root,c,graph):
    core.policy=policy;core.init(root,c,graph)

def source(c,job):
    s,i,p,mode,fold=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    sim=Simulation(s,core.seats_for(c,s,p,lineup),resource_observers=True)
    g=sim.game;rows=[];turn={};before=None
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.phase=="roll" and v.turn not in turn:
            turn[v.turn]=True
            before=(v.turn,v.seat,vector(v)[v.seat],g.score(v.seat,False))
        sim.advance(a)
        if before and (g.turn!=before[0] or g.winner is not None):
            t,h,x,vp=before
            rows.append([t,h,x,int(g.winner==h or g.score(h,False)>vp)])
            before=None
    assert g.winner is not None
    return [s,i,p,mode,fold,rows]

def train(rows):
    learn=[r for *_,f,q in rows if f=="fit" for r in q]
    held=[r for *_,f,q in rows if f=="held" for r in q]
    assert len(learn)>=1000 and len(held)>=500
    stats={};weights={}
    for name,n in (("coarse",COARSE),("full",len(FIELDS))):
        x=np.array([r[2][:n] for r in learn]);y=np.array([r[3] for r in learn])
        z=np.array([r[2][:n] for r in held]);h=np.array([r[3] for r in held])
        penalty=np.eye(n)*2.8;penalty[0,0]=.1
        b=np.zeros(n)
        def sig(t):return 1/(1+np.exp(-np.clip(t,-30.,30.)))
        for _ in range(28):
            p=sig(x@b)
            b+=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+penalty,x.T@(y-p)-penalty@b)
        v=sig(z@b)
        weights[name]=[round(float(i),8) for i in b]+[0.]*(len(FIELDS)-n)
        stats[name]=dict(brier=float(np.mean((h-v)**2)),logloss=float(-np.mean(h*np.log(v)+(1-h)*np.log1p(-v))),
                         held_events=int(h.sum()),expected=float(v.sum()))
    return weights,dict(fit_rows=len(learn),held_rows=len(held),heads=stats)

def audit(cfgs,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    result={}
    for n,c in cfgs:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;t=Counter();edits=[]
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"pace_info",None);t["proofs"]+=1
                q=getattr(b,"pace_info",None)
                if q:
                    old,selected,pressure,gain=q
                    assert a==selected and a in v.actions
                    t.update(menus=1,edits=int(old!=a))
                    if old!=a:
                        t[f"{old.kind}:{a.kind}"]+=1
                        edits.append([v.turn,old.kind,old.args,a.kind,a.args,pressure,gain])
            sim.advance(a)
        assert g.winner is not None
        result[n]=dict(won=int(g.winner==p),**t,**summary(g,p),edits_list=edits)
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
    meta=dict(experiment=169,objective=__doc__,incumbent=CONTROL,incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,fields=FIELDS,scale=SCALE)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(start+i,i,f,mode,fold) for start,n,mode,fold in (
                    (18847000,24,"mixed","fit"),(18848000,12,"mirror","fit"),
                    (18849000,18,"mixed","held"),(18850000,6,"mirror","held"))
                    for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
        w,r["calibration"]=train(r["source"]);r["weights"]=w
        save(a.output,r)
        print("calibration",r["calibration"],flush=True)
        arms={f"{k}:{m}":{**c,"architecture":ARCH,"pace_response":dict(weights=w[k],scale=SCALE,profile=m)}
              for k in w for m in PROFILES}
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
        fit={}
        for profile in PROFILES:
            k=f"full:{profile}";control=f"coarse:{profile}"
            fit[profile]={base:.75*paired(x[k],x[base])["gain"]+.25*paired(y[k],y[base])["gain"]
                          for base in ("incumbent",control)}
        m=max(fit,key=lambda v:min(fit[v].values()))
        cand,control=arms[f"full:{m}"],arms[f"coarse:{m}"]
        r.update(selection=fit,diagnostic_candidate=cand,coarse_control=control,candidate=None)
        save(a.output,r)
        print("selection",fit,flush=True)
        heads=r["calibration"]["heads"]
        if min(fit[m].values())>0 and heads["full"]["logloss"]<heads["coarse"]["logloss"]:
            for k in ("screen","conservative","mirror","strong"):
                configs={"candidate":cand,"incumbent":c}
                if k in ("screen","conservative"):configs["control"]=control
                rows=sample(k,configs);seed,n,_=PANELS[k]
                r[k]=core.describe({h:rows[h] for h in ("candidate","incumbent")},seed,n)
                if "control" in rows:r[k]["vs_control"]=paired(rows["candidate"],rows["control"])
                save(a.output,r)
                d=r[k]["paired"];unfinished=any(z["unfinished"] for z in r[k]["summary"].values())
                if k=="screen":r["screen_failed"]=(unfinished or d["gain"]<.015 or r[k]["vs_control"]["gain"]<=0)
                if k=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if k=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if k=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: matched purchase fit or held point-pace calibration"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,18901000+100*j+i,f) for i in range(12) for f in range(4)]
            rs=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rs:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
