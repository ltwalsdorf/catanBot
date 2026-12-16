"""Tune a common reserve for two compatible scoring projects."""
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
from planning_shared_reserve import ARCH,policy,options,select
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

WEIGHTS=(1.5,3.5,7.)
PILOT_START=22147000
PILOT_BOARDS=24
MIN_CONTRAST=12
PANELS=dict(fit_mixed=(22151000,24,"strong"),fit_strict=(22152000,18,"conservative"),
    screen=(22161000,108,"strong"),conservative=(22171000,108,"conservative"),
    mirror=(22181000,256,"mirror"),strong=(22191000,756,"strong"))


def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)


def is_padded_graph_sample(bot,exc):
    graph=getattr(bot,"bot",bot)
    return (type(graph).__module__=="ppo_policy" and type(graph).__name__=="PpoBot"
            and exc.args==(19,))


def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    out={}
    for key,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;trace=[];t=Counter()
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision()
            try:
                a=b.choose(v)
            except KeyError as exc:
                if not is_padded_graph_sample(b,exc) or any(x.kind=="skip" for x in v.actions):
                    raise
                out[key]=dict(unfinished=1,graph_sampling_failure=dict(turn=v.turn,actor=v.seat,
                    kind_index=19,phase=v.phase,legal_kinds=sorted({x.kind for x in v.actions})),trace=trace,**t)
                break
            if v.seat==p and getattr(b,"reserve_info",None):
                prior,revised,gap,denial=b.reserve_info
                assert revised==a and prior.kind in ("end","city","settlement","road","bank") and a.kind in ("end","city","settlement","road","bank")
                assert v.phase=="main" and not b.last_certificate and not b.last_winning_quote
                t["menus"]+=1
                if a!=prior:
                    g.validate(a);t["edits"]+=1
                    trace.append([v.turn,[prior.kind,prior.args],[a.kind,a.args],round(gap,7),round(denial,7)])
            sim.advance(a)
        if key in out:
            continue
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
        if v.seat==p and a.kind in ("end","city","settlement","road","bank"):
            menus=[options(b,v,a,locked=queued,mode=mode) for mode in ("shared","separate")]
            for w in WEIGHTS:
                candidate,control=[select(a,opts,weight=w)[0] for opts in menus]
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
    meta=dict(experiment=202,objective=__doc__,incumbent=CONTROL,incumbent_config=incumbent,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha(Path("simulator.py")),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,weights=WEIGHTS,audit_seed=22201000,
        pilot=[PILOT_START,PILOT_BOARDS,MIN_CONTRAST],
        design="Identical ordinary exact legal shortlist, common first project clock, geometrically compatible next pair and projected production/relaxed port model. Compare funding the paired recipes out of one reserve vs pricing each separately and reusing cards. At most one edit per focal turn, protected certificates unchanged. First action pays exact cost and updates roads/buildings/ports, but hypothetical funding uses continuous rates with capped 20-roll horizon; not a proof of future actions.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    variants={f"{mode}:{w}":{**incumbent,"architecture":ARCH,"shared_reserve":{"mode":mode,"weight":w}}
              for mode in ("shared","separate") for w in WEIGHTS}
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
                     candidate=None,diagnostic_candidate=variants[f"shared:{w}"],
                     separate_control=variants[f"separate:{w}"],audit={})
            save(a.output,r);return
        variants={k:c for k,c in variants.items() if c["shared_reserve"]["weight"] in keep}
        arms={**variants,"incumbent":incumbent}
        x=sample("fit_mixed",arms);y=sample("fit_strict",arms)
        def gain(w,k):
            name=f"shared:{w}"
            return .75*paired(x[name],x[k])["gain"]+.25*paired(y[name],y[k])["gain"]
        sel={str(w):{k:gain(w,k) for k in ("incumbent",f"separate:{w}")} for w in keep}
        w=max(keep,key=lambda w:min(sel[str(w)].values()))
        cand,control=variants[f"shared:{w}"],variants[f"separate:{w}"]
        r.update(selection=sel,selected_weight=w,diagnostic_candidate=cand,separate_control=control,candidate=None)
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
        else:r["decision"]="reject: shared reserve did not beat both fit controls"
        save(a.output,r)
        results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,22201000+100*j+i,f) for i in range(12) for f in range(4)]
            data=list(pool.map(partial(audit,[("candidate",cand),("incumbent",incumbent),("control",control)]),jobs,chunksize=2))
            totals={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,game in data:
                for k,z in game.items():totals[k].update({key:v for key,v in z.items() if type(v)==int})
            matched=[row for row in data if all(not v.get("unfinished") for v in row[4].values())]
            valid={k:Counter() for k in totals}
            for _,_,_,_,game in matched:
                for k,z in game.items():valid[k].update({key:v for key,v in z.items() if type(v)==int})
            results[mode]=dict(rows=data,completed_matched_games=len(matched),
                matched_totals={k:dict(z) for k,z in valid.items()},totals={k:dict(z) for k,z in totals.items()})
            print(mode,len(matched),{k:[z["won"],z["menus"],z["edits"],totals[k]["unfinished"]]
                   for k,z in valid.items()},flush=True)
        r["audit"]=results
    save(a.output,r);print(r["decision"],flush=True)

if __name__=="__main__":main()
