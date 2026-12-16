"""Tune a deterministic own-turn beam search against the same one-step leaf and champion."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_economy_beam import ARCH,policy,alternatives,merits
from planning_certified_finish import initial
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

WEIGHTS=(.55,1.15,2.1)
PILOT_START=20447000
PILOT_BOARDS=24
MIN_CONTRAST=12
PANELS=dict(fit_mixed=(20451000,24,"strong"),fit_strict=(20452000,18,"conservative"),
    screen=(20461000,108,"strong"),conservative=(20471000,108,"conservative"),
    mirror=(20481000,256,"mirror"),strong=(20491000,756,"strong"))


def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)


def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    out={}
    for key,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;trace=[];t=Counter()
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p and getattr(b,"beam_info",None):
                prior,revised,margin=b.beam_info
                assert revised==a
                assert v.phase=="main" and not b.last_certificate and not b.last_winning_quote
                t["menus"]+=1
                if a!=prior:
                    g.validate(a);t["edits"]+=1
                    trace.append([v.turn,[prior.kind,prior.args],[a.kind,a.args],round(margin,7)])
            sim.advance(a)
        assert g.winner is not None
        out[key]=dict(won=int(g.winner==p),trace=trace,**t,**summary(g,p))
    return [seed,i%6,p,mode,out]


def pilot(incumbent,job):
    seed,i,p=job
    sim=Simulation(seed,core.seats_for(incumbent,seed,p,standard.ORDERS[i%6],bool(i%2)),resource_observers=True)
    g=sim.game
    counts={str(w):Counter() for w in WEIGHTS}
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        queued=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==p:
            options=alternatives(b,v,a,queued)
            if options:
                root=initial(v)
                merits0=[merits(v,root,[z for z,_ in options],d) for d in (3,1)]
                for w in WEIGHTS:
                    choices=[]
                    for vals in merits0:
                        origin=vals[a]
                        q,z=max(options,key=lambda row:row[1]+w*(vals[row[0]]-origin))
                        choices.append(q if z+w*(vals[q]-origin)>.08 else a)
                    candidate,control=choices
                    k=("untouched" if candidate==control==a else "common_edit" if candidate==control else
                       "joint_only" if control==a else "independent_only" if candidate==a else "different_edits")
                    counts[str(w)][k]+=1
        sim.advance(a)
    assert g.winner is not None
    return [seed,i%6,p,{k:dict(rows) for k,rows in counts.items()}]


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
    meta=dict(experiment=185,objective=__doc__,incumbent=CONTROL,incumbent_config=incumbent,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha(Path("simulator.py")),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,weights=WEIGHTS,audit_seed=20501000,
        pilot=[PILOT_START,PILOT_BOARDS,MIN_CONTRAST],
        design="Compare capped three-action deterministic routes with one-step leaf scoring; no hidden draws, offers or replacement of certified wins. First require at least 12 of 96 frozen champion trajectories with candidate-versus-control action differences at a weight. Select by 75% ordinary and 25% strict matched fit gain, maximizing the worse of the two comparisons. Independent ordinary screen requires at least +1.5 percentage points. Strict diagnostic cannot rescue failure. Mirror and strong gates unchanged.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    variants={f"{mode}:{w}":{**incumbent,"architecture":ARCH,"economy_beam":{"depth":3 if mode=="joint" else 1,"weight":w}}
              for mode in ("joint","independent") for w in WEIGHTS}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={name:scores(rows) for name,rows in r[key].items()}
                save(a.output,r)
            print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        if "pilot_positions" not in r:
            jobs=[(PILOT_START+i,i,f) for i in range(PILOT_BOARDS) for f in range(4)]
            r["pilot_positions"]=list(pool.map(partial(pilot,incumbent),jobs,chunksize=2))
        stats={str(w):Counter() for w in WEIGHTS}
        contrast={str(w):0 for w in WEIGHTS}
        for _,_,_,item in r["pilot_positions"]:
            for key,ct in item.items():
                stats[key].update(ct)
                contrast[key]+=any(ct.get(k,0) for k in ("joint_only","independent_only","different_edits"))
        r.update(contrast_games=contrast,pilot_counts={k:dict(v) for k,v in stats.items()})
        keep=tuple(w for w in WEIGHTS if contrast[str(w)]>=MIN_CONTRAST)
        save(a.output,r);print("pilot",contrast,r["pilot_counts"],flush=True)
        if not keep:
            w=max(WEIGHTS,key=lambda w:contrast[str(w)])
            r.update(decision="reject: insufficient frozen-position contrast",selected_weight=w,
                     candidate=None,diagnostic_candidate=variants[f"joint:{w}"],
                     independent_control=variants[f"independent:{w}"],audit={})
            save(a.output,r);return
        variants={k:c for k,c in variants.items() if c["economy_beam"]["weight"] in keep}
        arms={**variants,"incumbent":incumbent}
        x=sample("fit_mixed",arms);y=sample("fit_strict",arms)
        def gain(w,k):
            name=f"joint:{w}"
            return .75*paired(x[name],x[k])["gain"]+.25*paired(y[name],y[k])["gain"]
        sel={str(w):{k:gain(w,k) for k in ("incumbent",f"independent:{w}")} for w in keep}
        w=max(keep,key=lambda w:min(sel[str(w)].values()))
        cand,control=variants[f"joint:{w}"],variants[f"independent:{w}"]
        r.update(selection=sel,selected_weight=w,diagnostic_candidate=cand,independent_control=control,candidate=None)
        save(a.output,r);print("selection",w,sel,flush=True)
        if min(sel[str(w)].values())>0:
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
        else:r["decision"]="reject: beam did not beat both fit controls"
        save(a.output,r)
        results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,20501000+100*j+i,f) for i in range(12) for f in range(4)]
            data=list(pool.map(partial(audit,[("candidate",cand),("incumbent",incumbent),("control",control)]),jobs,chunksize=2))
            totals={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,game in data:
                for k,z in game.items():totals[k].update({key:v for key,v in z.items() if type(v)==int})
            results[mode]=dict(rows=data,totals={k:dict(z) for k,z in totals.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"]] for k,z in totals.items()},flush=True)
        r["audit"]=results
    save(a.output,r);print(r["decision"],flush=True)

if __name__=="__main__":main()
