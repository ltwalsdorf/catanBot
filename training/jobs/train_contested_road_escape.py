"""Fit the unchanged Ch487 equal-cost road proposal on independent larger panels."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import gzip
import json

import numpy as np

import census_contested_road_escape as probe
from planning_economy_beam import access
from simulator import Action, COSTS, covers
from train_expert_disagreement import locked
from train_menu_relative_rank import tapes
from train_planning_v2 import save
from train_recent_pooled_economic_rank import dice, memory, sampled_future

SEED=50747000
BOARDS=144
QUOTA={"fit":14,"hold":12}
TAPES={"fit":6,"hold":8}
MARGIN=.045


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,s,t) for i in range(BOARDS)
            for s in range(4) for t in (False,True)]


def select(rows,fold):
    out=[]
    for strict in (False,True):
        rs=[r for r in rows if r["strict"]==strict and r["menu"] is not None]
        used=set()
        for r in sorted(rs,key=lambda r:sha256(f"{r['seed']}/{r['seat']}".encode()).digest()):
            if r["seed"] in used:
                continue
            out.append({**{k:r[k] for k in probe.KEYS},"position":r["menu"]})
            used.add(r["seed"])
            if len(used)==QUOTA[fold]:
                break
        if len(used)!=QUOTA[fold]:
            return []
    return out


def play(s,a,t,seat,sites):
    s=deepcopy(s,memory(s))
    g=s.game
    g.dice=dice(t^0x326D59)
    sampled_future(g,t^0x326D3A)
    nex=g.turn+4
    g.validate(a)
    s.advance(a)
    live=funded=None
    built=0
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,live,funded,built]
        bot,v=s.decision()
        if g.turn==nex and g.phase=="roll" and live is None:
            own={i for i in sites if g.buildings[i]==(seat,1) or g.buildings[i]==(seat,2)}
            live=int(bool(own or sites.intersection(access(tuple(g.buildings),tuple(g.roads),seat))))
        if g.turn==nex and v.seat==seat and g.phase=="main" and v.offer is None and funded is None:
            funded=int(covers(v.hand,COSTS["settlement"]) and
                       any(z.kind=="settlement" and z.args[0] in sites for z in v.actions))
        a=bot.choose(v)
        if v.seat==seat and g.turn<=nex and a.kind=="settlement" and a.args[0] in sites:
            built=1
        s.advance(a)
    raise ValueError("Unfinished continuation")


def label(task):
    from collections import Counter
    r,n=task
    q=r["position"]
    s=probe.core.source(*(r[k] for k in probe.KEYS))
    for i in range(q["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=q["step"]:
            s.advance(a)
    assert v.seat==r["seat"] and not (guard or locked(bot))
    assert probe.capture(bot,v,a,i,Counter())==q
    b=Action(q["actions"][1][0],tuple(q["actions"][1][1]))
    assert b in v.actions
    ts=tapes(r,n)
    pairs=[[play(s,z,t,r["seat"],set(q[k])) for z,k in ((a,"natural"),(b,"safe"))] for t in ts]
    return {**r,"position":{**q,"tapes":ts,"rollouts":pairs}}


def fit(rs):
    x=np.array([r["position"]["x"] for r in rs])
    y=np.array([np.mean([b[0]-a[0] for a,b in r["position"]["rollouts"]]) for r in rs])
    scale=np.maximum(.1,np.sqrt(np.mean(x*x,axis=0)))
    u=x/scale
    w=np.linalg.solve(u.T@u/len(u)+.65*np.eye(u.shape[1]), u.T@y/len(u))
    return {"scale":scale.tolist(),"weights":w.tolist()}


def stats(data,model):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in data if r["strict"]==strict]
        ranks=[float(np.asarray(q["x"])/model["scale"]@model["weights"]) for q in ps]
        used=[v>=MARGIN for v in ranks]
        equal=set(sorted(range(len(ps)),key=lambda i:(-ps[i]["delta"],i))[:sum(used)])
        arms={"natural":lambda i:0,"fixed":lambda i:1,
              "equal_score":lambda i:int(i in equal),"ranker":lambda i:int(used[i])}
        d=dict(menus=len(ps),tapes=sum(len(q["tapes"]) for q in ps),
               different=sum(v!=(i in equal) for i,v in enumerate(used)))
        for name,choose in arms.items():
            values=[z[choose(i)] for i,q in enumerate(ps) for z in q["rollouts"]]
            d[name]=dict(wins=sum(v[0] for v in values),edits=sum(choose(i) for i in range(len(ps))),
                         next_roll=sum(v[2] is not None for v in values),live=sum(v[2] or 0 for v in values),
                         next_main=sum(v[3] is not None for v in values),funded=sum(v[3] or 0 for v in values),
                         built=sum(v[4] for v in values))
        out[str(int(strict))]=d
    return out


def gate(d):
    return all(s["different"]>=2 and
               s["ranker"]["wins"]>=max(s[k]["wins"] for k in ("natural","fixed","equal_score"))+2
               for s in d.values())


def manifest():
    init,pins=probe.pins()
    pins["labels"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def run(p,workers):
    init,pins=manifest()
    r=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(), pins=pins,
           seed=SEED,boards=BOARDS,quota=QUOTA,tapes=TAPES,files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=probe.core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(probe.trace,jobs(fold),chunksize=2))
            r["files"][fold+"_census"]=probe.core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            r["coverage"][fold]=probe.metrics(rows)
            chosen=select(rows,fold)
            print(fold,r["coverage"][fold],len(chosen),flush=True)
            if not chosen:
                r["decision"]=f"{fold} coverage below frozen floor"
                break
            labels=list(pool.map(label,((x,TAPES[fold]) for x in chosen),chunksize=1))
            r["files"][fold+"_labels"]=probe.core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                m=fit(labels)
                mp=p.with_suffix(".model.json")
                save(mp,m)
                r["files"]["model"]=sha256(mp.read_bytes()).hexdigest()
            r[fold]=stats(labels,m)
            print(fold,r[fold],flush=True)
            if fold=="hold":
                r["gate"]=gate(r[fold])
                r["decision"]="Queue fresh full game validation" if r["gate"] else "No advancement"
            save(p,r)
    save(p,r)


def audit(p):
    init,pins=manifest()
    probe.core.core.init(*init)
    r=json.loads(p.read_bytes())
    assert r["pins"]==pins
    paths={}
    for k,h in r["files"].items():
        f=p.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz")
        assert sha256(f.read_bytes()).hexdigest()==h
        paths[k]=f
    if "model" in paths:
        m=json.loads(paths["model"].read_bytes())
    boards,ts=set(),set()
    replays=0
    def read(f):
        return json.loads(gzip.decompress(paths[f].read_bytes()))
    for fold in ("fit","hold"):
        if fold+"_census" not in paths:
            assert fold=="hold" and not r["gate"]
            break
        rows=read(fold+"_census")
        keys=[tuple(x[k] for k in probe.KEYS) for x in rows]
        assert keys==jobs(fold) and not boards & {x[0] for x in keys}
        boards.update(x[0] for x in keys)
        assert probe.metrics(rows)==r["coverage"][fold]
        chosen=select(rows,fold)
        if not chosen:
            assert not r["gate"] and fold+"_labels" not in paths
            for strict in (False,True):
                row=max((x for x in rows if x["strict"]==strict),key=lambda x:x["funnel"].get("escape_quality_and_score",0))
                assert probe.trace(tuple(row[k] for k in probe.KEYS))==row
                replays+=1
            break
        labels=read(fold+"_labels")
        assert len(labels)==len(chosen)
        for orig,rec in zip(chosen,labels,strict=True):
            q=rec["position"]
            assert {**rec,"position":{k:v for k,v in q.items() if k not in ("tapes","rollouts")}}==orig
            assert q["tapes"]==tapes(orig,TAPES[fold]) and not ts.intersection(q["tapes"])
            ts.update(q["tapes"])
            assert len(q["rollouts"])==TAPES[fold] and all(len(pair)==2 and
                all(len(z)==5 and z[0] in (0,1) and z[1]>=q["turn"] and
                z[2] in (None,0,1) and z[3] in (None,0,1) and z[4] in (0,1) for z in pair)
                for pair in q["rollouts"])
        for orig,rec in zip(chosen,labels,strict=True):
            if chosen.index(orig)%QUOTA[fold]<2:
                assert label((orig,TAPES[fold]))==rec
                replays+=1
        if fold=="fit":
            assert fit(labels)==m
        assert stats(labels,m)==r[fold]
        if fold=="hold":
            assert gate(r[fold])==r["gate"]
    result=dict(passed=True,boards=len(boards),branches=2*len(ts),exact_replays=replays,
                report_sha256=sha256(p.read_bytes()).hexdigest())
    save(p.with_suffix(".audit.json"),result)
    print(result)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    if a.audit:
        audit(a.output)
    else:
        run(a.output,a.workers)
