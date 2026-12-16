"""Learn local public-action values from nearby board-clustered continuations."""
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
from planning_local_choice import ARCH,COORDS,LINEAR,make,policy,linear_input,predict
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

MARGINS=(.025,.055)
MIN_DISAGREEMENT=10
PANELS=dict(fit_mixed=(20551000,24,"strong"),fit_strict=(20552000,18,"conservative"),
    screen=(20561000,108,"strong"),conservative=(20571000,108,"conservative"),
    mirror=(20581000,256,"mirror"),strong=(20591000,756,"strong"))
TAPES=(0x6A2F1921,0x5E6A923D,0x103DAC8E)

def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)

def branch(sim,act,seed,p):
    s=snapshot(sim);g=s.game;start=g.turn
    pre=g.score(p,False)
    g.dice=dice(seed);g.validate(act);s.advance(act)
    near=None
    for _ in range(20000):
        if near is None and (g.turn>=start+4 or g.winner is not None):
            near=g.score(p,False)-pre
        if g.winner is not None:return [int(g.winner==p),near,g.score(p,True),g.turn]
        b,v=s.decision();s.advance(b.choose(v))
    raise RuntimeError("Unfinished local-choice continuation")

def source(c,job):
    seed,i,p,fold,strict=job
    bots=core.seats_for(c,seed,p,standard.ORDERS[i%6],strict)
    bots[p]=make(seed*4+p,p,{**c,"local_choice":{"mode":"local","data":[],"floor":0}},True)
    sim=Simulation(seed,bots,resource_observers=True);g=sim.game
    rng=Random(seed*4+p+91);found=None;count=0
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p and b.choice_info:
            assert b.choice_info[0]==b.choice_info[1]==a
            count+=1
            if rng.randrange(count)==0:
                alt,x=rng.choice(b.choice_menu)
                assert len(x)==COORDS+2
                found=(snapshot(sim),a,alt,x,v.turn)
        sim.advance(a)
    assert g.winner is not None
    case=None
    if found:
        ss,a,b,x,t=found
        case=dict(turn=t,anchor=[a.kind,a.args],alternative=[b.kind,b.args],features=x,
                  tapes=[[k,branch(ss,a,k,p),branch(ss,b,k,p)] for k in [(seed*4+p)^m for m in TAPES]])
    return dict(seed=seed,focal=p,fold=fold,strict=strict,exposures=count,case=case)

def target(case):
    return sum((b[0]-a[0])+.10*(b[1]-a[1]) for _,a,b in case["tapes"])/len(case["tapes"])


def fit(rows):
    cases={k:[r for r in rows if r["fold"]==k and r["case"]] for k in ("fit","held")}
    assert len(cases["fit"])>=30 and len(cases["held"])>=20
    fit,held=cases["fit"],cases["held"]
    lut={seed:i for i,seed in enumerate(sorted({r["seed"] for r in fit}))}
    local=[list(r["case"]["features"])+[lut[r["seed"]],round(100*target(r["case"]))] for r in fit]
    u=np.array([linear_input(r["case"]["features"]) for r in fit])
    y=np.array([target(r["case"]) for r in fit])
    q=np.array([target(r["case"]) for r in held])
    penalty=np.eye(LINEAR)*5.;penalty[0,0]=1.5
    w=np.linalg.solve(u.T@u+penalty,u.T@y).round(8).tolist()
    data={"linear":w,"local":local}
    estimates={k:np.array([predict(k,d,r["case"]["features"]) for r in held]) for k,d in data.items()}
    tab={k:dict(held_mse=float(np.mean((q-z)**2)),zero_mse=float(np.mean(q*q)),
                 nonzero=int(np.count_nonzero(z))) for k,z in estimates.items()}
    contrasts={}
    for f in MARGINS:
        contrasts[str(f)]=int(np.count_nonzero((estimates["local"]>f)!=(estimates["linear"]>f)))
        for k,z in estimates.items():
            changed=[r["case"] for s,r in zip(z,held) if s>f]
            tab[k][str(f)]=dict(edits=len(changed),terminal=[
                sum(r["tapes"][j][2][0]-r["tapes"][j][1][0] for r in changed) for j in range(len(TAPES))],
                next_lap_points=sum(b[1]-a[1] for r in changed for _,a,b in r["tapes"]))
    return data,dict(samples={k:len(v) for k,v in cases.items()},heads=tab,held_contrast=contrasts)


def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    res={}
    for key,c in arms:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;trace=[];t=Counter()
        for _ in range(20000):
            if g.winner is not None:break
            bot,v=sim.decision();a=bot.choose(v)
            if v.seat==p and getattr(bot,"choice_info",None):
                before,new,estimate=bot.choice_info
                assert new==a and not bot.last_certificate and not bot.last_winning_quote
                t["menus"]+=1
                if a!=before:
                    g.validate(a);t["edits"]+=1
                    trace.append([v.turn,[before.kind,before.args],[a.kind,a.args],estimate])
            sim.advance(a)
        assert g.winner is not None
        res[key]=dict(won=int(g.winner==p),trace=trace,**t,**summary(g,p))
    return [seed,i%6,p,mode,res]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=186,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,feature_width=COORDS,linear_width=LINEAR,tape_masks=TAPES,margins=MARGINS,
        minimum_held_disagreement=MIN_DISAGREEMENT,held_gate="Local held MSE below linear and zero; at least 10 positive-threshold disagreements on held matched pairs. Fit and formal release gates unchanged.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(start+i,i,f,fold,strict) for start,n,fold,strict in (
                (20547000,25,"fit",False),(20547500,12,"fit",True),
                (20549000,19,"held",False),(20549500,9,"held",True))
                for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
            save(a.output,r)
        w,r["causal_fit"]=fit(r["source"])
        save(a.output,r);print("fit",r["causal_fit"],flush=True)
        arms={f"{key}:{s}":{**c,"architecture":ARCH,"local_choice":{"mode":key,"data":w[key],"floor":s}}
              for key in ("linear","local") for s in MARGINS}
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        h=r["causal_fit"]
        kept=tuple(s for s in MARGINS if h["held_contrast"][str(s)]>=MIN_DISAGREEMENT)
        good=h["heads"]["local"]["held_mse"]<min(h["heads"]["linear"]["held_mse"],h["heads"]["local"]["zero_mse"])
        if not kept or not good:
            s=MARGINS[0]
            r.update(decision="reject: local fit did not clear held calibration and action contrast",
                     diagnostic_candidate=arms[f"local:{s}"],linear_control=arms[f"linear:{s}"],
                     candidate=None,audit={})
            save(a.output,r);return
        arms={k:v for k,v in arms.items() if v["local_choice"]["floor"] in kept}
        x=sample("fit_mixed",{**arms,"incumbent":c});y=sample("fit_strict",{**arms,"incumbent":c})
        sel={str(s):{k:.75*paired(x[f"local:{s}"],x[k])["gain"]+
                       .25*paired(y[f"local:{s}"],y[k])["gain"]
                       for k in ("incumbent",f"linear:{s}")} for s in kept}
        s=max(kept,key=lambda z:min(sel[str(z)].values()))
        cand,control=arms[f"local:{s}"],arms[f"linear:{s}"]
        r.update(selection=sel,diagnostic_candidate=cand,linear_control=control,candidate=None)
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
        else:r["decision"]="reject: local choice did not beat both fit controls"
        audit_results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,20601000+100*j+i,f) for i in range(12) for f in range(4)]
            rr=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rr:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            audit_results[mode]=dict(rows=rr,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z.get("menus",0),z.get("edits",0),z.get("proofs",0)] for k,z in calc.items()},flush=True)
        r["audit"]=audit_results
    save(a.output,r);print(r["decision"],flush=True)
if __name__=="__main__":main()
