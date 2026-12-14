"""Calibrate public Knight response, then fit the utilization of the duration estimate."""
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
from planning_robber_duration import ARCH,FIELDS,GENERAL,policy,features,footprint
from planning_winning_offer import WinningOfferBot
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PANELS=dict(fit_mixed=(18351000,24,"strong"),fit_strict=(18352000,18,"conservative"),
    screen=(18361000,108,"strong"),conservative=(18371000,108,"conservative"),
    mirror=(18381000,256,"mirror"),strong=(18391000,756,"strong"))
SCALES=(2.,5.)

def init(root,c,graph):
    core.policy=policy
    core.init(root,c,graph)

def source(c, job):
    seed, i, focal, mirror=job
    lineup=("incumbent",)*3 if mirror else standard.ORDERS[i%6]
    sim=Simulation(seed,core.seats_for(c,seed,focal,lineup),resource_observers=True)
    rows=[];seen=set()
    for _ in range(20000):
        if sim.game.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if (isinstance(b,WinningOfferBot) and v.phase=="roll" and v.development_sizes[v.seat]
                and v.turn not in seen):
            seen.add(v.turn)
            rows.append([v.turn,v.seat,list(features(v,v.seat,footprint(v,v.robber))),int(a.kind=="knight")])
        sim.advance(a)
    assert sim.game.winner is not None
    return [seed,i,focal,mirror,rows]

def train(rows):
    tr=[row for s,i,p,m,seq in rows if i%4!=0 for row in seq]
    te=[row for s,i,p,m,seq in rows if i%4==0 for row in seq]
    assert len(tr)>250 and len(te)>100 and sum(r[3] for r in te)>20
    base={}
    w={}
    def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-35.,35.)))
    for name,n in (("general",GENERAL),("durable",len(FIELDS))):
        x=np.array([r[2][:n] for r in tr]); y=np.array([r[3] for r in tr])
        z=np.array([r[2][:n] for r in te]); h=np.array([r[3] for r in te])
        penalty=np.eye(n)*1.8;penalty[0,0]=.10
        b=np.zeros(n)
        for _ in range(24):
            p=sigmoid(x@b)
            b+=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+penalty,x.T@(y-p)-penalty@b)
        pred=sigmoid(z@b)
        wt=[round(float(g),8) for g in b]+[0.]*(len(FIELDS)-n)
        w[name]=wt
        base[name]=dict(weights=wt,brier=float(np.mean((pred-h)**2)),
                        logloss=float(-np.mean(h*np.log(pred)+(1-h)*np.log1p(-pred))),
                        expected=float(pred.sum()),observed=int(h.sum()))
    return w,dict(train=len(tr),held=len(te),by_arm=base)

def diagnostic(cfgs,job):
    seed,i,focal,mode=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    result={}
    for name,c in cfgs:
        sim=Simulation(seed,core.seats_for(c,seed,focal,lineup,mode=="strict"),resource_observers=True)
        counts=Counter(); trace=[]
        for _ in range(20000):
            if sim.game.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==focal:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"duration_info",None)
                    counts["proofs"]+=1
                info=getattr(b,"duration_info",None)
                if info:
                    old,new,x,y=info
                    assert new==a and a in v.actions
                    counts["menus"]+=1
                    counts["edits"]+=old!=new
                    counts["tile_edits"]+=old.args[0]!=new.args[0]
                    if old!=new:trace.append([v.turn,old.args,new.args,x,y])
            sim.advance(a)
        g=sim.game;assert g.winner is not None
        result[name]=dict(won=int(g.winner==focal),**counts,**summary(g,focal),trace=trace)
    return [seed,i%6,focal,mode,result]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    args=p.parse_args()
    raw=(args.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((args.pages/"bots.json").read_text())}
    graph=(args.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=164, objective=__doc__, incumbent=CONTROL, incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,fields=FIELDS)
    meta=json.loads(json.dumps(meta))
    r=json.loads(args.output.read_text()) if args.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,
                             initargs=(str(args.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(start+i,i,f,m) for start,n,m in ((18347000,24,False),(18348000,12,True))
                for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
        w,r["calibration"]=train(r["source"])
        save(args.output,r)
        print("calibration",r["calibration"],flush=True)
        def cfg(n,scale):
            return {**c,"architecture":ARCH,"robber_duration":{"weights":w[n],"scale":scale}}
        grid={f"{n}:{s}":cfg(n,s) for n in w for s in SCALES}
        r["configs"]=grid
        def sample(k,models):
            seed,n,mode=PANELS[k]; key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",args.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(args.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        mixed=sample("fit_mixed",{**grid,"incumbent":c})
        strict=sample("fit_strict",{**grid,"incumbent":c})
        fit={}
        for k in grid:
            mm=paired(mixed[k],mixed["incumbent"])["gain"]
            ss=paired(strict[k],strict["incumbent"])["gain"]
            fit[k]=.75*mm+.25*ss
        k=max((k for k in grid if k.startswith("durable:")),key=fit.get)
        h=k.replace("durable:","general:")
        cand,control=grid[k],grid[h]
        r.update(selection=fit,chosen=k,matched_control=h,diagnostic_candidate=cand,candidate=None)
        save(args.output,r)
        print("fit",fit,flush=True)
        if fit[k]>0 and fit[k]>fit[h] and r["calibration"]["by_arm"]["durable"]["logloss"]<r["calibration"]["by_arm"]["general"]["logloss"]:
            for mode in ("screen","conservative","mirror","strong"):
                arms={"candidate":cand,"incumbent":c}
                if mode in ("screen","conservative"):arms["control"]=control
                a=sample(mode,arms); seed,n,_=PANELS[mode]
                r[mode]=core.describe({t:a[t] for t in ("candidate","incumbent")},seed,n)
                if "control" in a:r[mode]["vs_control"]=paired(a["candidate"],a["control"])
                save(args.output,r)
                d=r[mode]["paired"]; u=any(v["unfinished"] for v in r[mode]["summary"].values())
                if mode=="screen":r["screen_failed"]=(u or d["gain"]<.015 or r[mode]["vs_control"]["gain"]<=0)
                if mode=="conservative" and r["screen_failed"]:
                    r["decision"]="reject: screen";break
                if mode=="mirror" and (u or d["ci95"][0]<=-.03):
                    r["decision"]="reject: mirror guardrail";break
                if mode=="strong":
                    r["decision"]="promote" if not u and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: fitted public tile hazard did not clear matched calibration and selection"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(18401000+100*j+i,i,f,mode) for i in range(12) for f in range(4)]
            arms=[("candidate",cand),("incumbent",c),("control",control)]
            rows=list(pool.map(partial(diagnostic,arms),jobs,chunksize=2))
            totals={name:Counter() for name,_ in arms}
            for _,_,_,_,games in rows:
                for n,metrics in games.items():
                    totals[n].update({key:value for key,value in metrics.items() if isinstance(value,int)})
            r["audit"][mode]=dict(rows=rows,totals={k:dict(v) for k,v in totals.items()})
            print(mode,{n:[v["won"],v["menus"],v["edits"]] for n,v in totals.items()},flush=True)
    save(args.output,r)
    print(r["decision"],flush=True)

if __name__=="__main__":main()
