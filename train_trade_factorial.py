"""Select a larger trade premium and stronger defense as factorial components."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from subprocess import check_output
import json
from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_winning_offer import policy
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

FACTORS = {
    "premium": {"trade_premium": {"premium": .82, "opening": 3.35, "minimum": 1.34}},
    "guard": {"counteroffer": {"risk": .57}, "trade_defense": {"opponent": 1.65, "reserve": .40}},
}
ARMS = {"premium": ("premium",), "guard": ("guard",), "combined": ("premium", "guard")}
WEIGHTS = (.60, .25, .15)
FIT_FLOOR = -.06
PANELS = dict(fit_mixed=(21247000,36,"strong"), fit_strict=(21252000,24,"conservative"),
    fit_mirror=(21253000,18,"mirror"), screen=(21261000,108,"strong"),
    conservative=(21271000,108,"conservative"), mirror=(21281000,256,"mirror"),
    strong=(21291000,756,"strong"))

def population(c):
    rows = {}
    for name, factors in ARMS.items():
        d = dict(c)
        for factor in factors:
            for group, delta in FACTORS[factor].items():
                d[group] = {**d[group], **delta}
        # Construct the actual runtime to validate the checkpoint at the boundary.
        policy(3,0,d)
        rows[name] = d
    return rows

def selection(fit):
    result = {}
    for arm in ARMS:
        gains = [paired(p[arm],p["incumbent"])["gain"] for p in fit]
        interaction = [paired(p[arm],p[base])["gain"] for base in ("premium","guard") for p in fit] if arm == "combined" else []
        vs_parts = [sum(w*g for w,g in zip(WEIGHTS,interaction[offset:offset+3]))
                    for offset in range(0,len(interaction),3)]
        weighted = sum(w*g for w,g in zip(WEIGHTS,gains))
        unfinished = any(scores(p[key])["unfinished"] for p in fit for key in (arm,"incumbent"))
        result[arm] = {"regime_gain":gains,"weighted_gain":weighted,
                       "vs_parts_weighted":vs_parts,
                       "eligible":not unfinished and min(gains)>=FIT_FLOOR and weighted>0
                                  and all(g>0 for g in vs_parts)}
    return result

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
    meta=dict(experiment=193,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,factors=FACTORS,fit_weights=WEIGHTS,fit_regime_floor=FIT_FLOOR,
        design='Matched 2x2 factorial on existing premium and defense controls. Select a positive weighted gain with no regime below -6 pp. Joint arm must also beat both single factors on weighted fit; screen uses the second-ranked fit arm as diagnostic control.')
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        arms=population(c)
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        modes=[sample(k,{**arms,"incumbent":c}) for k in ("fit_mixed","fit_strict","fit_mirror")]
        sel=selection(modes)
        ordered=sorted(ARMS,key=lambda name:(sel[name]["eligible"],sel[name]["weighted_gain"]),reverse=True)
        selected, runner_up=ordered[:2]
        cand,control=arms[selected],arms[runner_up]
        r.update(selection=sel,selected=selected,control=runner_up,diagnostic_candidate=cand,ablation_control=control,candidate=None)
        save(a.output,r);print("selection",selected,sel,flush=True)
        if sel[selected]["eligible"]:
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
        else:r["decision"]="reject: no factorial arm passed matched fit"
        audit_results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,21301000+100*j+i,f) for i in range(12) for f in range(4)]
            rr=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rr:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            audit_results[mode]=dict(rows=rr,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z.get("decision_road",0),z.get("decision_buy",0),z.get("proofs",0)] for k,z in calc.items()},flush=True)
        r["audit"]=audit_results
    save(a.output,r);print(r["decision"],flush=True)
if __name__=="__main__":main()
