"""Test a public, seat-specific premium-counter fallback against matched table pooling."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json

from fit_dense_value import CONTROL,PIN
from planning_counter_flex import ARCH,WEIGHTS,policy,BargainBook,menu,select
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PILOT_START=23847000
PILOT_BOARDS=36
MIN_CONTRAST=12
PANELS=dict(fit_mixed=(23851000,24,"strong"),fit_strict=(23852000,18,"conservative"),
    screen=(23861000,108,"strong"),conservative=(23871000,108,"conservative"),
    mirror=(23881000,256,"mirror"),strong=(23891000,756,"strong"))


def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)


def pilot(incumbent,job):
    seed,i,p=job
    sim=Simulation(seed,core.seats_for(incumbent,seed,p,standard.ORDERS[i%6],bool(i%2)),resource_observers=True)
    g=sim.game
    counts={str(w):Counter() for w in WEIGHTS};events=[]
    book=BargainBook(p)
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        queued=v.seat==p and bool(b.cert_queue)
        a=b.choose(v)
        if v.seat==p and a.kind=="counter":
            rows=menu(b,v,a,queued)
            if rows:
                rival=a.args[0]
                events.append([v.turn,a.args,[[q.args,x] for q,x in rows],
                    book.estimate(rival,"seat"),book.estimate(rival,"pooled")])
                for w in WEIGHTS:
                    candidate,control=[select(a,rows,book,k,w) for k in ("seat","pooled")]
                    k=("untouched" if candidate==control==a else "common_edit" if candidate==control else
                       "seat_only" if control==a else "pooled_only" if candidate==a else "different_edits")
                    counts[str(w)][k]+=1
        n=len(g.events)
        sim.advance(a)
        book.observe(g.events[n:],sim.bots[p].tracker.afford_probability)
    assert g.winner is not None
    return [seed,i%6,p,{k:dict(rows) for k,rows in counts.items()},events]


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
    meta=dict(experiment=219,objective=__doc__,incumbent=CONTROL,incumbent_config=incumbent,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha(Path("simulator.py")),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,weights=WEIGHTS,
        pilot=[PILOT_START,PILOT_BOARDS,MIN_CONTRAST],
        design="Keep the incumbent premium counter unless a smoothed public completion book suggests a low willingness to pay. Weight refusals by evidence of affordability, take successes only from actual transfers, and censor confirmation cancels. Compare only the named seat against table pooling with averaged counts. The replacement is a legitimate one-for-one counter with the same sold card, plausible target stock, improved focal build progress, and strict opponent threat constraints. Never alter original acceptance, protected certificates, or late-game actions.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    variants={f"{mode}:{w}":{**incumbent,"architecture":ARCH,"counter_flex":{"mode":mode,"weight":w}}
              for mode in ("seat","pooled") for w in WEIGHTS}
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
        for _,_,_,item,_ in r["pilot_positions"]:
            for key,ct in item.items():
                stats[key].update(ct)
                contrast[key]+=any(ct.get(k,0) for k in ("seat_only","different_edits"))
        r.update(contrast_games=contrast,pilot_counts={k:dict(v) for k,v in stats.items()})
        keep=tuple(w for w in WEIGHTS if contrast[str(w)]>=MIN_CONTRAST)
        save(a.output,r);print("pilot",contrast,r["pilot_counts"],flush=True)
        if not keep:
            w=max(WEIGHTS,key=lambda w:contrast[str(w)])
            r.update(decision="reject: insufficient frozen-position contrast",selected_weight=w,
                     candidate=None,diagnostic_candidate=variants[f"seat:{w}"],
                     pooled_control=variants[f"pooled:{w}"])
            save(a.output,r);return
        variants={k:c for k,c in variants.items() if c["counter_flex"]["weight"] in keep}
        arms={**variants,"incumbent":incumbent}
        x=sample("fit_mixed",arms);y=sample("fit_strict",arms)
        def gain(w,k):
            name=f"seat:{w}"
            return .75*paired(x[name],x[k])["gain"]+.25*paired(y[name],y[k])["gain"]
        sel={str(w):{k:gain(w,k) for k in ("incumbent",f"pooled:{w}")} for w in keep}
        w=max(keep,key=lambda w:min(sel[str(w)].values()))
        cand,control=variants[f"seat:{w}"],variants[f"pooled:{w}"]
        r.update(selection=sel,selected_weight=w,diagnostic_candidate=cand,pooled_control=control,candidate=None)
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
        else:r["decision"]="reject: personal counter adjustment did not beat both fit controls"
        save(a.output,r)
    print(r["decision"],flush=True)

if __name__=="__main__":main()
