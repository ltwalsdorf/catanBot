"""Compare representative and urgent-loss-weighted late maritime action ranking."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
import census_score_pressure_menus as ref
from simulator import Action
from train_first_menu_prevalence_rank import KEYS, core, digest, locked, tapes
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch

SEEDS={"fit":51747000,"hold":51749000}
BOARDS=84
CELLS=("eight_plus/close/bank>end","eight_plus/behind/bank>end")
FIT=((True,3),(False,5))
HOLD=6
TAPES={"fit":6,"hold":8}
MARGIN=.045


def locate(sim,k,f,target=None):
    found={}
    for i in range(20000):
        if f=="hold" and len(found)==len(CELLS):
            break
        if sim.game.winner is not None:
            break
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if a.kind=="bank" and v.seat==k[2] and sim.game.active==k[2] and not guard and not locked(b):
            c=ref.phase(v)
            key=f"{c}/bank>end"
            if key in CELLS and key not in found:
                # Keep the same Ch497 checks, but skip unrelated candidate families.
                known={f"{c}/bank>{q}" for q in core.KINDS if q!="end"}
                opts=ref.options(b,v,a,i,known,c)
                if key in opts:
                    m=opts[key]
                    found[key]=m
                    if target is not None and target["key"]==key:
                        assert m==target["position"]
                        return sim,v,a
        sim.advance(a)
    else:
        raise ValueError("Natural trajectory did not finish")
    if target is not None:
        raise ValueError("Labeled menu did not replay")
    r={**dict(zip(KEYS,k,strict=True)),"menus":found}
    if f=="fit":
        assert sim.game.winner is not None
        r.update(winner=sim.game.winner,end_turn=sim.game.turn)
    return r


def scan(job):
    f,k=job
    return locate(core.source(*k),k,f)


def jobs(f):
    return [(f,(SEEDS[f]+i,i%6,p,s)) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def select(rows,f):
    ranked=sorted(rows,key=lambda r:sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest())
    out=[]
    for s in (False,True):
        used=set()
        # Reserve rare urgent boards for both directions before selecting other rows.
        for urgency,n in (FIT if f=="fit" else ((None,HOLD),)):
            for key in CELLS:
                chosen=[]
                for r in ranked:
                    if r["strict"]!=s or r["seed"] in used or key not in r["menus"]:
                        continue
                    p=r["menus"][key]
                    if urgency is not None and ref.urgent_loss(r,p)!=urgency:
                        continue
                    chosen.append({**{k:r[k] for k in KEYS},"key":key,"position":p,
                                   **({"urgent":urgency} if urgency is not None else {})})
                    used.add(r["seed"])
                    if len(chosen)==n:
                        break
                if len(chosen)!=n:
                    return []
                out.extend(chosen)
    return out


def coverage(rows,f):
    out={}
    for s in (False,True):
        z={}
        for k in CELLS:
            q=[r for r in rows if r["strict"]==s and k in r["menus"]]
            z[k]=dict(games=len(q),boards=len({r["seed"] for r in q}))
            if f=="fit":
                urgent=[r for r in q if ref.urgent_loss(r,r["menus"][k])]
                z[k].update(urgent_games=len(urgent),urgent_boards=len({r["seed"] for r in urgent}))
        out[str(int(s))]=z
    return out


def label(job):
    r,n=job
    k=tuple(r[j] for j in KEYS)
    s,v,a=locate(core.source(*k),k,"fit",target=r)
    kind,args=r["position"]["actions"][1]
    b=Action(kind,tuple(args))
    assert a.kind=="bank" and b.kind=="end" and b in v.actions
    ts=tapes(r,n)
    return {**r,"tapes":ts,
            "outcomes":[[branch(s,x,t,r["seat"]) for x in (a,b)] for t in ts]}


def features(r):
    p=r["position"]
    s=r["seat"]
    own=p["scores"][s]
    top=max(p["scores"][:s]+p["scores"][s+1:])
    return [1,own/10,top/10,(top-own)/4,p["score_gap"]/8,
            *[v/5 for v in p["contrast"]]]


def weights(rows,c,urgent_mass):
    counts=Counter((r["strict"],r["key"],r["urgent"]) for r in rows)
    w=[]
    for r in rows:
        q=c[str(int(r["strict"]))][r["key"]]
        p=.5 if urgent_mass else q["urgent_games"]/q["games"]
        z=p if r["urgent"] else 1-p
        w.append(z/counts[(r["strict"],r["key"],r["urgent"])])
    v=np.array(w)
    return v/v.sum()


def fit(rows,c):
    x=np.asarray([features(r) for r in rows])
    y=np.asarray([np.mean([b[0]-a[0] for a,b in r["outcomes"]]) for r in rows])
    scale=np.maximum(.15,np.sqrt((x*x).mean(axis=0)))
    u=x/scale
    heads={}
    for k in ("representative","enriched"):
        w=weights(rows,c,k=="enriched")
        heads[k]=np.linalg.solve((u.T*w)@u+.65*np.eye(u.shape[1]),u.T@(w*y)).tolist()
    return dict(scale=scale.tolist(),heads=heads)


def metrics(rows,m):
    out={}
    for s in (False,True):
        q=[r for r in rows if r["strict"]==s]
        u=np.asarray([features(r) for r in q])/m["scale"]
        score={k:u@v for k,v in m["heads"].items()}
        masks={k:set(np.flatnonzero(v>=MARGIN)) for k,v in score.items()}
        masks["equal_edit"]=set(np.argsort(-score["representative"],kind="stable")[:len(masks["enriched"])])
        masks.update(natural=set(),fixed=set(range(len(q))))
        out[str(int(s))]=dict(tapes=sum(len(r["tapes"]) for r in q),
            wins={k:sum(pair[int(i in pick)][0] for i,r in enumerate(q) for pair in r["outcomes"]) for k,pick in masks.items()},
            edits={k:len(pick) for k,pick in masks.items()},
            different=len(masks["equal_edit"]^masks["enriched"]))
    return out


def pins():
    i,h=ref.pins()
    return i,{**h,"paired_rank":digest(Path(__file__))}


def run(p,workers):
    i,h=pins()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seeds=SEEDS,pins=h,
             files={},folds={},scope="selected conditional terminal labels")
    def dump(k,rows):
        out["files"][k]=core.write_raw(p.with_suffix(f".{k}.gz"),rows)
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        for f in SEEDS:
            rows=list(pool.map(scan,jobs(f),chunksize=2))
            c=coverage(rows,f)
            q=select(rows,f)
            dump(f+"_census",rows)
            out["folds"][f]=dict(coverage=c,menus=len(q))
            save(p,out)
            print(f,c,len(q),flush=True)
            if not q:
                break
            d=list(pool.map(label,((r,TAPES[f]) for r in q),chunksize=1))
            dump(f+"_labels",d)
            if f=="fit":
                m=fit(d,c)
                f1=p.with_suffix(".model.json")
                save(f1,m)
                out["files"]["model"]=digest(f1)
            out["folds"][f]["stats"]=metrics(d,m)
            print(f,out["folds"][f]["stats"],flush=True)
            save(p,out)


def audit(p):
    i,h=pins()
    out=json.loads(p.read_bytes())
    assert out["pins"]==h and out["seeds"]==SEEDS
    core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==out["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    checked=0
    used,boards=set(),set()
    for f,d in out["folds"].items():
        cs=read(f+"_census")
        ks=[tuple(r[k] for k in KEYS) for r in cs]
        assert ks==[k for _,k in jobs(f)] and not boards.intersection(q[0] for q in ks)
        boards.update(q[0] for q in ks)
        assert coverage(cs,f)==d["coverage"]
        if f=="hold":
            assert all("winner" not in r and "end_turn" not in r for r in cs)
        q=select(cs,f)
        assert len(q)==d["menus"]
        if not q:
            break
        data=read(f+"_labels")
        cells=set()
        for x,r in zip(q,data,strict=True):
            assert {k:r[k] for k in x}==x and r["tapes"]==tapes(x,TAPES[f])
            assert not used.intersection(r["tapes"])
            used.update(r["tapes"])
            assert len(r["outcomes"])==len(r["tapes"]) and all(
                len(x)==2 and all(w in (0,1) and t>=r["position"]["turn"] for w,t in x) for x in r["outcomes"])
            cell=r["strict"],r["key"],r.get("urgent")
            if cell not in cells:
                assert label((x,TAPES[f]))==r
                checked+=1
                cells.add(cell)
        if f=="fit":
            m=read("model")
            assert fit(data,d["coverage"])==m
        assert metrics(data,m)==d["stats"]
    result=dict(passed=True,exact_replays=checked,branches=2*len(used),report_sha256=digest(p))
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
