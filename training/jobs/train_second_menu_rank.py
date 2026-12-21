"""Fit a second economic decision ranker across prior legal action prefixes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from itertools import product
import gzip
import json

import numpy as np
from simulator import Action
import train_second_menu_support as probe
from train_recent_pooled_economic_rank import branch
from train_planning_v2 import save

SEEDS={"fit":51347000,"hold":51349000}
TARGETS=("bank>end","road>end")
QUOTA=4
TAPES={"fit":6,"hold":8}
MARGIN=.045


def jobs(fold):
    return [(SEEDS[fold]+i,i%6,p,s) for i in range(probe.BOARDS)
            for p in range(4) for s in (False,True)]


def select(rows):
    out=[]
    ordered=sorted(rows,key=lambda r:sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest())
    for strict in (False,True):
        used=set()
        for direction,arm in product(TARGETS,(0,1)):
            take=[i for i in ordered if i["strict"]==strict and i["seed"] not in used
                  and i["position"] and i["position"]["direction"]==direction
                  and all(q["status"]=="menu" for q in i["next"])
                  and i["next"][arm]["position"]["direction"]==direction]
            picked={}
            for r in take:
                picked.setdefault(r["seed"],r)
                if len(picked)==QUOTA:
                    break
            if len(picked)<QUOTA:
                return []
            used.update(picked)
            out.extend({**r,"arm":arm} for r in picked.values())
    return out


def move(p,i):
    k,args=p["actions"][i]
    return Action(k,tuple(args))


def reconstruct(r):
    s=probe.core.source(*(r[k] for k in probe.KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        b,v=s.decision()
        guard=probe.locked(b)
        a=b.choose(v)
        if i<p["step"]:
            s.advance(a)
    assert v.seat==r["seat"] and not guard and not probe.locked(b)
    assert probe.menu(b,v,a,i)==p
    # Use the exact prefix tape and no change to the incumbent between menus.
    g=s.game
    g.dice=probe.dice(r["tape"]^0x493C47)
    probe.sampled_future(g,r["tape"]^0x4931A9)
    first=move(p,r["arm"])
    assert first in v.actions
    s.advance(first)
    expected=r["next"][r["arm"]]["position"]
    for offset in range(1,expected["step"]+1):
        assert g.winner is None
        b,v=s.decision()
        guard=probe.locked(b)
        a=b.choose(v)
        if g.active==r["seat"] and v.seat==r["seat"] and v.turn>p["turn"] and not guard and not probe.locked(b):
            q=probe.menu(b,v,a,offset)
            if q:
                assert q==expected
                alt=move(q,1)
                assert alt in v.actions and alt!=a
                return s,q,(a,alt)
        s.advance(a)
    raise ValueError("Second menu not found")


def label(job):
    r,n=job
    s,p,actions=reconstruct(r)
    # Terminal branch replaces the spent prefix generator before advancing.
    s.game.dice=None
    keys=list(range(r["tape"]+1,r["tape"]+1+n))
    return {**r,"second":p,"tapes":keys,
            "outcomes":[[branch(s,a,t,r["seat"]) for a in actions] for t in keys]}


def fit(rows):
    x=np.asarray([r["second"]["x"] for r in rows])
    y=np.asarray([np.mean([b[0]-a[0] for a,b in r["outcomes"]]) for r in rows])
    scale=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    z=x/scale
    heads={}
    for k in ("natural_only","swapped_only","pooled"):
        use=np.array([k=="pooled" or r["arm"]==int(k=="swapped_only") for r in rows])
        m=z[use]
        heads[k]=np.linalg.solve(m.T@m/len(m)+.65*np.eye(m.shape[1]),
                                  m.T@y[use]/len(m)).tolist()
    return dict(scale=scale.tolist(),heads=heads)


def stats(rows,m):
    out={}
    for strict in (False,True):
        rs=[r for r in rows if r["strict"]==strict]
        u=np.array([r["second"]["x"] for r in rs])/m["scale"]
        score={k:u@v for k,v in m["heads"].items()}
        masks={k:set(np.flatnonzero(v>=MARGIN)) for k,v in score.items()}
        for k in ("natural_only","swapped_only"):
            masks[k+"_equal"]=set(np.argsort(-score[k],kind="stable")[:len(masks["pooled"])])
        masks.update(natural=set(),fixed=set(range(len(rs))))
        out[str(int(strict))]=dict(
            tapes=sum(len(r["tapes"]) for r in rs),
            conditional_wins={str(i):{k:sum(t[int(j in mask)][0] for j,r in enumerate(rs)
                     if r["arm"]==i for t in r["outcomes"]) for k,mask in masks.items()} for i in (0,1)},
            edits={k:len(mask) for k,mask in masks.items()},
            diversity={k:len(mask^masks["pooled"]) for k,mask in masks.items() if k.endswith("_equal")})
    return out


def pins():
    i,h=probe.pinner()
    return i,{**h,"second_rank":probe.digest(Path(__file__))}


def run(p,workers):
    ini,h=pins()
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                seeds=SEEDS,pins=h,files={},folds={},scope="conditional terminal labels only")
    with ProcessPoolExecutor(workers,initializer=probe.core.core.init,initargs=ini) as pool:
        for fold in SEEDS:
            rows=list(pool.map(probe.source_trace,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=probe.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            plan=select(rows)
            report["folds"][fold]=dict(coverage=probe.report(rows),selected=len(plan))
            save(p,report)
            if not plan:
                print(fold,"insufficient board-disjoint coverage",flush=True)
                return
            print(fold,len(plan),"selected; labeling",flush=True)
            data=list(pool.map(label,((r,TAPES[fold]) for r in plan),chunksize=1))
            report["files"][fold+"_labels"]=probe.write_raw(p.with_suffix(f".{fold}_labels.gz"),data)
            if fold=="fit":
                m=fit(data)
                f=p.with_suffix(".model.json")
                save(f,m)
                report["files"]["model"]=probe.digest(f)
            report["folds"][fold]["stats"]=stats(data,m)
            save(p,report)
            print(fold,report["folds"][fold]["stats"],flush=True)


def audit(p):
    report=json.loads(p.read_bytes())
    ini,h=pins()
    assert report["pins"]==h and report["seeds"]==SEEDS
    probe.core.core.init(*ini)
    boardset,all_tapes=set(),set()
    checks=0
    def data(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert probe.digest(f)==report["files"][k]
        b=f.read_bytes()
        return json.loads(b if k=="model" else gzip.decompress(b))
    for fold,r in report["folds"].items():
        c=data(fold+"_census")
        keys=[tuple(x[k] for k in probe.KEYS) for x in c]
        assert keys==jobs(fold) and not boardset&{k[0] for k in keys}
        boardset.update(k[0] for k in keys)
        assert probe.report(c)==r["coverage"]
        plan=select(c)
        assert len(plan)==r["selected"]
        if not plan:
            break
        ys=data(fold+"_labels")
        cells=set()
        for x,y in zip(plan,ys,strict=True):
            assert {k:y[k] for k in x}==x
            assert y["second"]==x["next"][x["arm"]]["position"]
            assert y["tapes"]==list(range(x["tape"]+1,x["tape"]+1+TAPES[fold]))
            assert not all_tapes.intersection(y["tapes"])
            all_tapes.update(y["tapes"])
            assert len(y["outcomes"])==len(y["tapes"]) and all(
                len(t)==2 and all(w in (0,1) and n>=y["second"]["turn"] for w,n in t)
                for t in y["outcomes"])
            cell=x["strict"],x["position"]["direction"],x["arm"]
            if cell not in cells:
                assert label((x,TAPES[fold]))==y
                checks+=1
                cells.add(cell)
        if fold=="fit":
            m=data("model")
            assert fit(ys)==m
        assert stats(ys,m)==r["stats"]
    result=dict(passed=True,exact_replays=checks,branches=2*len(all_tapes),report_sha256=probe.digest(p))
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
