"""Tune quote memory against the resource events that invalidate a refusal."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_quote_staleness import ARCH,policy,RefusalBook
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

WEIGHTS=(.8,2.4,5.)
PILOT_START=23247000
PILOT_BOARDS=24
MIN_CONTRAST=12
PANELS=dict(fit_mixed=(23251000,24,"strong"),fit_strict=(23252000,18,"conservative"),
    screen=(23261000,108,"strong"),conservative=(23271000,108,"conservative"),
    mirror=(23281000,256,"mirror"),strong=(23291000,756,"strong"))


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
            if v.seat==p and getattr(b,"staleness_info",None):
                assert v.phase=="main" and max(v.scores)<8
                assert not b.last_certificate and not b.last_winning_quote
                t["menus"]+=1
                trace.append([v.turn,[a.kind,a.args],[[x.args,risk] for x,risk in b.staleness_info]])
            sim.advance(a)
        if key in out:
            continue
        assert g.winner is not None
        out[key]=dict(won=int(g.winner==p),trace=trace,**t,**summary(g,p))
    return [seed,i%6,p,mode,out]


def preview(b,v,cfg,book):
    clone=policy(0,v.seat,cfg)
    clone.__dict__.update(deepcopy(b.__dict__))
    clone.refusals=book
    return clone.choose(v)


def pilot(incumbent,job):
    seed,i,p=job
    sim=Simulation(seed,core.seats_for(incumbent,seed,p,standard.ORDERS[i%6],bool(i%2)),resource_observers=True)
    g=sim.game
    book=RefusalBook()
    counts={str(w):Counter() for w in WEIGHTS}
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        focal=v.seat==p and v.phase=="main" and v.offer is None and max(v.scores)<8 and any(book.rows)
        frozen=deepcopy(b) if focal else None
        a=b.choose(v)
        if focal and a.kind=="offer":
            # Only downranking, with the same action and random tie-break menu.
            if not (b.last_winning_quote or b.last_certificate):
                for w in WEIGHTS:
                    results=[preview(frozen,v,{**incumbent,"architecture":ARCH,
                                        "quote_staleness":{"style":m,"weight":w}},book) for m in ("resource","clock")]
                    candidate,control=results
                    k=("untouched" if candidate==control==a else "common_edit" if candidate==control else
                       "resource_only" if control==a else "clock_only" if candidate==a else "different_edits")
                    counts[str(w)][k]+=1
        n=len(g.events)
        sim.advance(a)
        book.observe(e for e in g.events[n:] if e.viewers is None)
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
    meta=dict(experiment=213,objective=__doc__,incumbent=CONTROL,incumbent_config=incumbent,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha(Path("simulator.py")),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,weights=WEIGHTS,audit_seed=23301000,
        pilot=[PILOT_START,PILOT_BOARDS,MIN_CONTRAST],
        design="Rerank ordinary inherited offers only. A recipient’s rejection of identical or more generous terms from the same maker decays if resource evidence changes: affected public resource events increment per-card epochs; unknown theft or discards invalidate conservatively. Fixed-clock rejection control differs only in validity/decay. Winning quotes and other phases unaffected.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    variants={f"{mode}:{w}":{**incumbent,"architecture":ARCH,"quote_staleness":{"style":mode,"weight":w}}
              for mode in ("resource","clock") for w in WEIGHTS}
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
                contrast[key]+=any(ct.get(k,0) for k in ("resource_only","different_edits"))
        r.update(contrast_games=contrast,pilot_counts={k:dict(v) for k,v in stats.items()})
        keep=tuple(w for w in WEIGHTS if contrast[str(w)]>=MIN_CONTRAST)
        save(a.output,r);print("pilot",contrast,r["pilot_counts"],flush=True)
        if not keep:
            w=max(WEIGHTS,key=lambda w:contrast[str(w)])
            r.update(decision="reject: insufficient frozen-position contrast",selected_weight=w,
                     candidate=None,diagnostic_candidate=variants[f"resource:{w}"],
                     clock_control=variants[f"clock:{w}"],audit={})
            save(a.output,r);return
        variants={k:c for k,c in variants.items() if c["quote_staleness"]["weight"] in keep}
        arms={**variants,"incumbent":incumbent}
        x=sample("fit_mixed",arms);y=sample("fit_strict",arms)
        def gain(w,k):
            name=f"resource:{w}"
            return .75*paired(x[name],x[k])["gain"]+.25*paired(y[name],y[k])["gain"]
        sel={str(w):{k:gain(w,k) for k in ("incumbent",f"clock:{w}")} for w in keep}
        w=max(keep,key=lambda w:min(sel[str(w)].values()))
        cand,control=variants[f"resource:{w}"],variants[f"clock:{w}"]
        r.update(selection=sel,selected_weight=w,diagnostic_candidate=cand,clock_control=control,candidate=None)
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
        else:r["decision"]="reject: port-aware premium pricing did not beat both fit controls"
        save(a.output,r)
        results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,23301000+100*j+i,f) for i in range(12) for f in range(4)]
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
            print(mode,len(matched),{k:[z["won"],z["menus"],sum(len(x[2]) for _,_,_,_,row in data for x in row[k].get("trace",[])),totals[k]["unfinished"]]
                   for k,z in valid.items()},flush=True)
        r["audit"]=results
    save(a.output,r);print(r["decision"],flush=True)

if __name__=="__main__":main()
