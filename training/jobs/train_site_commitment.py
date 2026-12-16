"""Learn the terminal value of promptly securing contested settlements."""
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
from planning_site_commitment import ARCH,WIDTH,make,policy,predict
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

MARGINS=(.04,.09)
PANELS=dict(fit_mixed=(19551000,24,"strong"),fit_strict=(19552000,18,"conservative"),
    screen=(19561000,108,"strong"),conservative=(19571000,108,"conservative"),
    mirror=(19581000,256,"mirror"),strong=(19591000,756,"strong"))
TAPES=(0x5689ADD5,0x117027C3)

def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)

from board import NEIGHBORS,settlement_site_open
from simulator import longest_road
from planning_settlement_race import accessible_rivals

def branch(sim,act,seed,p,target,site):
    s=snapshot(sim);g=s.game
    start=g.turn;old=[g.score(q,False) for q in range(4)];offset=len(g.events)
    s.game.validate(act);g.dice=dice(seed);s.advance(act)
    near=None
    for _ in range(20000):
        if near is None and (g.turn>=start+4 or g.winner is not None):
            rival_claim=int(any(e.kind=="build" and e.data[0]!=p and e.data[1]=="settlement"
                    and e.data[2] in (site,*NEIGHBORS[site]) for e in g.events[offset:]))
            secured=int(g.buildings[site] is not None and g.buildings[site][0]==p)
            near=[secured,rival_claim,int(settlement_site_open(g.buildings,site)),
                  g.score(p,False)-old[p],g.score(target,False)-old[target]]
        if g.winner is not None:return near+[int(g.winner==p),int(g.winner==target),g.turn]
        b,v=s.decision();s.advance(b.choose(v))
    raise RuntimeError("Unfinished contested-site fork")

def source(c,job):
    seed,i,p,fold,strict=job
    bots=core.seats_for(c,seed,p,standard.ORDERS[i%6],strict)
    bots[p]=make(seed*4+p,p,{**c,"site_commitment":{"weights":[0.]*WIDTH,"margin":0,"mode":"fitted"}},True)
    sim=Simulation(seed,bots,resource_observers=True);g=sim.game
    rng=Random(seed*4+p+49);found=None;count=0; exposure=Counter()
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p and v.phase=="main" and v.offer is None:
            sites=[z.args[0] for z in v.actions if z.kind=="settlement"]
            if sites:
                exposure["legal_settlement"]+=1
                exposure["legal_action:"+a.kind]+=1
                if any(accessible_rivals(v,i) for i in sites):
                    exposure["contested_legal"]+=1
                    exposure["contested_action:"+a.kind]+=1
                    if max(v.scores)<9 and v.scores[p]<8:
                        exposure["ordinary_contested"]+=1
                        exposure["ordinary_contested_action:"+a.kind]+=1
                        if a.kind in ("road","bank","buy","end"):
                            ls=tuple(longest_road(v.buildings,v.roads,i) for i in range(4)) if a.kind=="road" else None
                            base=b.score(v,a,ls)
                            gap=max(b.score(v,z) for z in v.actions if z.kind=="settlement" and accessible_rivals(v,z.args[0]))-base
                            exposure["candidate_protected" if b.last_certificate or b.last_winning_quote else
                                     "candidate_gap_below_floor" if gap < -6 else "candidate_close"]+=1
        if v.seat==p and b.commitment_info:
            assert b.commitment_info[0]==b.commitment_info[1]==a
            count+=1
            if rng.randrange(count)==0:
                alt,q,x=rng.choice(b.commitment_menu)
                found=(snapshot(sim),a,alt,q,x,v.turn)
        sim.advance(a)
    assert g.winner is not None
    case=None
    if found:
        ss,a,b,q,x,t=found;site=b.args[0]
        tapes=[(seed*4+p)^m for m in TAPES]
        case=dict(turn=t,anchor=[a.kind,a.args],site=site,rival=q,features=x,
                  tapes=[[k,branch(ss,a,k,p,q,site),branch(ss,b,k,p,q,site)] for k in tapes])
    return dict(seed=seed,focal=p,fold=fold,strict=strict,exposures=count,opportunity_counts=dict(exposure),case=case,won=g.winner==p)

def utility(z):
    # Focal terminal outcome dominates; the first-lap point gap is only shaping.
    return z[5]+.13*z[3]-.10*z[4]-.10*z[6]

def fit(rows):
    cases={k:[r["case"] for r in rows if r["fold"]==k and r["case"]] for k in ("fit","held")}
    assert len(cases["fit"])>=15 and len(cases["held"])>=8
    X=np.array([r["features"] for r in cases["fit"]]);y=np.array([np.mean([utility(b)-utility(a) for _,a,b in r["tapes"]]) for r in cases["fit"]])
    w=np.linalg.solve(X.T@X+np.eye(WIDTH)*3.,X.T@y).round(8).tolist()
    report=dict(samples={k:len(v) for k,v in cases.items()},models={})
    for k in ("fitted","heuristic"):
        for m in MARGINS:
            chosen=[r for r in cases["held"] if predict(w,k,r["features"])>m]
            report["models"][f"{k}:{m}"]=dict(exposure=len(chosen),win_deltas=[
                sum(r["tapes"][j][2][5]-r["tapes"][j][1][5] for r in chosen) for j in range(2)],
                blocked_delta=sum(b[1]-a[1] for r in chosen for _,a,b in r["tapes"]),
                focal_point_delta=sum(b[3]-a[3] for r in chosen for _,a,b in r["tapes"]))
    report["totals"]={}
    for k,z in cases.items():
        t=Counter()
        for r in z:
            for _,a,b in r["tapes"]:
                for j,key in enumerate(("secured","rival_claim","vacant","focal_points","rival_points","won","rival_won")):
                    t[f"base_{key}"]+=a[j];t[f"settle_{key}"]+=b[j]
        report["totals"][k]=dict(t)
    return w,report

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
            if v.seat==p and getattr(bot,"commitment_info",None):
                before,new,q,estimate=bot.commitment_info
                assert new==a and not bot.last_certificate and not bot.last_winning_quote
                t["menus"]+=1
                if a!=before:
                    g.validate(a);t["edits"]+=1
                    assert a.kind=="settlement"
                    threats=accessible_rivals(v,a.args[0])
                    assert q in threats
                    t["closed_options"]+=sum(len(z) for z in threats.values())
                    trace.append([v.turn,before.kind,a.args[0],q,estimate])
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
    meta=dict(experiment=176,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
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
        if "source" not in r or "opportunity_counts" not in r["source"][0]:
            jobs=[(start+i,i,f,fold,strict) for start,n,fold,strict in (
                (19547000,28,"fit",False),(19547500,14,"fit",True),
                (19549000,20,"held",False),(19549500,10,"held",True))
                for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2))
            save(a.output,r)
        observed={k:sum(1 for z in r["source"] if z["fold"]==k and z["case"]) for k in ("fit","held")}
        if observed["fit"]<15 or observed["held"]<8:
            counts={}
            for k in observed:
                c2=Counter()
                for z in r["source"]:
                    if z["fold"]==k:c2.update(z["opportunity_counts"])
                counts[k]=dict(c2)
            r.update(decision="reject: insufficient contested-defer opportunities",
                     causal_fit={"samples":observed,"minimum":{"fit":15,"held":8}},
                     opportunity_counts=counts,audit={},candidate=None)
            save(a.output,r);print(r["decision"],counts,flush=True);return
        w,r["causal_fit"]=fit(r["source"])
        save(a.output,r);print("fit",r["causal_fit"],flush=True)
        arms={f"{key}:{s}":{**c,"architecture":ARCH,"site_commitment":{"weights":w,"margin":s,"mode":key}}
              for key in ("heuristic","fitted") for s in MARGINS}
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        x=sample("fit_mixed",{**arms,"incumbent":c});y=sample("fit_strict",{**arms,"incumbent":c})
        sel={str(s):{k:.75*paired(x[f"fitted:{s}"],x[k])["gain"]+
                       .25*paired(y[f"fitted:{s}"],y[k])["gain"]
                       for k in ("incumbent",f"heuristic:{s}")} for s in MARGINS}
        s=max(MARGINS,key=lambda z:min(sel[str(z)].values()))
        cand,control=arms[f"fitted:{s}"],arms[f"heuristic:{s}"]
        r.update(selection=sel,diagnostic_candidate=cand,readiness_control=control,candidate=None)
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
        else:r["decision"]="reject: site commitment did not beat both fit controls"
        audit_results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,19601000+100*j+i,f) for i in range(12) for f in range(4)]
            rr=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rr:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            audit_results[mode]=dict(rows=rr,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z.get("menus",0),z.get("edits",0),z.get("closed_options",0)] for k,z in calc.items()},flush=True)
        r["audit"]=audit_results
    save(a.output,r);print(r["decision"],flush=True)
if __name__=="__main__":main()
