"""Calibrate soft end-turn hand evidence with legal build geometry, then validate whole games."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from math import log,fsum
from subprocess import check_output
import json

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_pass_belief import ARCH,policy,PassTracker
from resource_tracker import ResourceTracker
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

WEIGHTS=(.55,.82)
CAL_STARTS=((20147000,24,"fit"),(20149000,18,"held"))
PANELS=dict(screen=(20161000,108,"strong"),conservative=(20171000,108,"conservative"),
    mirror=(20181000,256,"mirror"),strong=(20191000,756,"strong"))


def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)


def calibrate(incumbent,job):
    seed,i,p,fold=job
    sim=Simulation(seed,core.seats_for(incumbent,seed,p,standard.ORDERS[i%6],bool(i%2)),resource_observers=True)
    g=sim.game
    trackers={"incumbent":ResourceTracker(p),**{f"{k}:{w}":PassTracker(p,k,w)
                for k in ("legal","cost") for w in WEIGHTS}}
    stats={k:Counter() for k in trackers}
    seen=0
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        before=len(g.events);sim.advance(a)
        o,=g.resource_views(before,(p,))
        for tr in trackers.values():tr.update(o)
        if a.kind!="end" or v.seat==p:
            continue
        seen+=1
        # True hands are used only to score a frozen public shadow; never passed
        # to its update(), the simulated policies, or the runtime model.
        actual=tuple(g.players[v.seat].cards)
        h=tuple(tuple(z.cards) for z in g.players)
        for key,tr in trackers.items():
            assert tr.joint_probability(h)>0
            dist=tr.hand_probabilities(v.seat)
            q=dist.get(actual,0.)
            assert q>0
            stats[key].update(nll=-log(q),brier=1-2*q+fsum(x*x for x in dist.values()),
                              ambiguous=int(len(dist)>1))
    assert g.winner is not None
    for k,tr in trackers.items():
        stats[k]["updated"]=getattr(tr,"updated",0)
        stats[k]["ends"]=seen
    return [seed,i%6,p,fold,{k:dict(z) for k,z in stats.items()}]


def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    out={}
    for key,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();sim.advance(b.choose(v))
        assert g.winner is not None
        tr=sim.bots[p].tracker
        out[key]=dict(won=int(g.winner==p),evidence_turns=getattr(tr,"ends",0),
            informative_turns=getattr(tr,"updated",0),**summary(g,p))
    return [seed,i%6,p,mode,out]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    sha=lambda p:sha256(p.read_bytes()).hexdigest()
    model=a.pages/"models"/(CONTROL+".json")
    assert sha(model)==PIN
    incumbent=json.loads(model.read_text())
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=182,objective=__doc__,incumbent=CONTROL,incumbent_config=incumbent,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha(Path("simulator.py")),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,weights=WEIGHTS,audit_seed=20201000,
        calibration_starts=CAL_STARTS,design="Fit minimum rival marginal hand log loss, independent held improvement versus unweighted tracker and hand-cost control; only then run independent win-rate qualification, with strict diagnostics and untouched mirror and strong panels.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    variants={f"{mode}:{w}":{**incumbent,"architecture":ARCH,"pass_belief":{"mode":mode,"discount":w}}
              for mode in ("legal","cost") for w in WEIGHTS}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={name:scores(rows) for name,rows in r[key].items()}
                save(a.output,r)
            print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        if "calibration" not in r:
            jobs=[(start+i,i,f,fold) for start,n,fold in CAL_STARTS for i in range(n) for f in range(4)]
            r["calibration"]=list(pool.map(partial(calibrate,incumbent),jobs,chunksize=2))
            save(a.output,r)
        stats={}
        for fold in ("fit","held"):
            acc={k:Counter() for k in (*variants,"incumbent")}
            for _,_,_,name,rec in r["calibration"]:
                if name==fold:
                    for k,v in rec.items():acc[k].update(v)
            stats[fold]={k:{**v,"mean_nll":v["nll"]/v["ends"],"mean_brier":v["brier"]/v["ends"]} for k,v in acc.items()}
        winners={m:min((k for k in variants if k.startswith(m+":")),key=lambda k:stats["fit"][k]["mean_nll"])
                 for m in ("legal","cost")}
        cand,control=(variants[winners[k]] for k in ("legal","cost"))
        key=winners["legal"]
        held=stats["held"]
        qualifies=(held[key]["updated"]>=30 and
                   all(held[key]["mean_nll"]<held[b]["mean_nll"] and held[key]["mean_brier"]<=held[b]["mean_brier"]
                       for b in ("incumbent",winners["cost"])))
        r.update(selection=winners,calibration_summary=stats,diagnostic_candidate=cand,cost_control=control,candidate=None)
        save(a.output,r);print("calibration",json.dumps(stats),flush=True)
        if qualifies:
            for name in ("screen","conservative","mirror","strong"):
                cfg={"candidate":cand,"incumbent":incumbent}
                if name in ("screen","conservative"):cfg["control"]=control
                rows=sample(name,cfg);seed,n,_=PANELS[name]
                r[name]=core.describe({k:rows[k] for k in ("candidate","incumbent")},seed,n)
                if "control" in rows:
                    r[name].update(vs_control=paired(rows["candidate"],rows["control"]),control=scores(rows["control"]))
                save(a.output,r)
                d=r[name]["paired"];unfinished=any(z["unfinished"] for z in r[name]["summary"].values())
                if name=="screen":r["screen_failed"]=unfinished or d["gain"]<.015
                if name=="conservative" and r["screen_failed"]:
                    r["decision"]="reject: independent screen";break
                if name=="mirror" and (unfinished or d["ci95"][0]<=-.03):
                    r["decision"]="reject: mirror";break
                if name=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:
            r["decision"]=("reject: insufficient independently held informative end turns"
                if held[key]["updated"]<30 else "reject: held calibration scores did not improve both controls")
        save(a.output,r)
        results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,20201000+100*j+i,f) for i in range(12) for f in range(4)]
            data=list(pool.map(partial(audit,[("candidate",cand),("incumbent",incumbent),("control",control)]),jobs,chunksize=2))
            totals={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,game in data:
                for k,z in game.items():totals[k].update({key:v for key,v in z.items() if type(v)==int})
            results[mode]=dict(rows=data,totals={k:dict(z) for k,z in totals.items()})
            print(mode,{k:[z["won"],z["evidence_turns"],z["informative_turns"]] for k,z in totals.items()},flush=True)
        r["audit"]=results
    save(a.output,r);print(r["decision"],flush=True)

if __name__=="__main__":main()
