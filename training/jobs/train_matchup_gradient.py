"""Fit an update that improves the least responsive matchup strata."""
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
from planning_winning_offer import policy
from matchup_gradient import REGIMES,EPS,AXES,H,population,apply,directions
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

STEPS=(.12,.26)
PANELS=dict(fit_mixed=(19851000,24,"strong"),fit_strict=(19852000,18,"conservative"),
    fit_mirror=(19853000,18,"mirror"),screen=(19861000,108,"strong"),conservative=(19871000,108,"conservative"),
    mirror=(19881000,256,"mirror"),strong=(19891000,756,"strong"))
TAPES=(0x5689ADD5,0x117027C3)

def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)

def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    res={}
    for key,c in arms:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;changes=[];t=Counter()
        for _ in range(20000):
            if g.winner is not None:break
            bot,v=sim.decision();a=bot.choose(v)
            if v.seat==p:
                t["decision_"+a.kind]+=1
                t["proofs"]+=bool(bot.last_certificate or bot.last_winning_quote)
            sim.advance(a)
        assert g.winner is not None
        res[key]=dict(won=int(g.winner==p),changes=changes,**t,**summary(g,p))
    return [seed,i%6,p,mode,res]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=179,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,steps=STEPS,axes=AXES,hadamard=H.tolist(),epsilon=EPS,probe_seed=19847000,probe_boards=30)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        probes={}
        pop=list(population(c).items())
        for regime,mode in (("mix","strong"),("strict","conservative"),("mirror","mirror")):
            k="probe_"+regime+"_raw"
            if k not in r:
                r[k]=core.run(pool,pop,19847000,30,mode,k+"_partial",a.output,r)
                save(a.output,r)
            probes[regime]=r[k]
        r["gradient"]=directions(probes)
        print("gradient",r["gradient"],flush=True)
        arms={f"{key}:{s}":apply(c,[s*x for x in r["gradient"][key]]) for key in ("balanced","pooled") for s in STEPS}
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        modes=[sample(k,{**arms,"incumbent":c}) for k in ("fit_mixed","fit_strict","fit_mirror")]
        sel={}
        for s in STEPS:
            gains={j:[paired(x[f"balanced:{s}"],x[j])["gain"] for x in modes]
                   for j in ("incumbent",f"pooled:{s}")}
            sel[str(s)]={j:dict(gains=v,weighted=.60*v[0]+.25*v[1]+.15*v[2]) for j,v in gains.items()}
        s=max(STEPS,key=lambda q:min(z["weighted"] for z in sel[str(q)].values()))
        cand,control=arms[f"balanced:{s}"],arms[f"pooled:{s}"]
        r.update(selection=sel,step=s,diagnostic_candidate=cand,pooled_control=control,candidate=None)
        save(a.output,r);print("selection",s,sel,flush=True)
        if min(z["weighted"] for z in sel[str(s)].values())>0:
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
        else:r["decision"]="reject: matchup-balanced update did not beat both fit controls"
        audit_results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,19901000+100*j+i,f) for i in range(12) for f in range(4)]
            rr=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rr:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            audit_results[mode]=dict(rows=rr,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z.get("decision_road",0),z.get("decision_buy",0),z.get("proofs",0)] for k,z in calc.items()},flush=True)
        r["audit"]=audit_results
    save(a.output,r);print(r["decision"],flush=True)
if __name__=="__main__":main()
