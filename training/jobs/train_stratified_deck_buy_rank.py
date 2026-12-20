"""Use draw-type stratification only in the offline purchase teacher."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from random import Random
from subprocess import check_output

import numpy as np
from simulator import Action
from train_recent_pooled_economic_rank import memory,dice,sampled_future
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_buy_wait_race_value as base

SEED=48947000
BOARDS=60
CAP=12
FLOOR=10
MARGIN=.025
RIDGE=1.5
KEYS=base.KEYS


def keys(fold):
    start=SEED+2000*(fold=="hold")
    return [(start+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def trace(k):
    sim=base.core.source(*k)
    for i in range(20000):
        if sim.game.winner is not None:
            return None,None
        b,v=sim.decision()
        was=locked(b)
        a=b.choose(v)
        if v.seat==k[2] and not was and not locked(b):
            p=base.capture(b,v,a,i)
            if p:
                return p,sim
        sim.advance(a)
    raise RuntimeError("Unfinished trajectory")


def census(k):
    p,_=trace(k)
    return {**dict(zip(KEYS,k,strict=True)),"position":p}


def select(rows):
    out=[]
    for strict in (False,True):
        cells={}
        for r in rows:
            if r["strict"]==strict and r["position"]:
                cells.setdefault(r["seed"],r)
        if len(cells)<FLOOR:
            return []
        out.extend(list(cells.values())[:CAP])
    return out


def conditional_deck(deck,kind,t):
    rest=sorted(deck)
    rest.remove(kind)
    Random(t^0x308C6261).shuffle(rest)
    return rest+[kind]


def simulate(sim,a,t,seat,kind):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(t^0x326D59)
    sampled_future(g,t^0x326D3A)
    if kind is not None:
        g.deck=conditional_deck(g.deck,kind,t)
    top=g.deck[-1]
    s.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            return top,int(g.winner==seat),g.turn
        b,v=s.decision()
        s.advance(b.choose(v))
    raise RuntimeError("Unfinished paired continuation")


def label(args):
    fold,r=args
    p,s=trace(tuple(r[k] for k in KEYS))
    if p!=r["position"]:
        raise ValueError("Prefix mismatch")
    a,b=[Action(x) for x in p["actions"]]
    c=Counter(s.game.deck) if fold=="fit" else None
    # Tape namespaces are independent across fit teachers and held sampling.
    prefix=8192*r["seed"]+256*r["seat"]+128*int(r["strict"])
    def sample(t,k):
        x,y=(simulate(s,m,t,r["seat"],k) for m in (a,b))
        if x[0]!=y[0] or k is not None and x[0]!=k:
            raise ValueError("Not the same initial deck draw in both arms")
        return [t,x[0],list(x[1:]),list(y[1:])]
    n=len(c) if c is not None else 10
    iid=[sample(prefix+i,None) for i in range(n)]
    strata=[(k,c[k],sample(prefix+64+i,k)) for i,k in enumerate(sorted(c))] if c is not None else []
    return dict(row=r,iid=iid,strata=strata)


def target(r,k):
    if k=="iid":
        return np.mean([z[3][0]-z[2][0] for z in r["iid"]])
    data=r["strata"]
    return sum(w*(z[3][0]-z[2][0]) for _,w,z in data)/sum(w for _,w,z in data)


def fit(rows):
    x=np.asarray([z["row"]["position"]["x"] for z in rows])
    scale=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    q=x/scale
    A=q.T@q+RIDGE*np.eye(q.shape[1])
    heads={k:np.linalg.solve(A,q.T@np.asarray([target(z,k) for z in rows])).tolist() for k in ("iid","strata")}
    return dict(scale=scale.tolist(),heads=heads)


def metrics(rows,model):
    out={}
    for s in (False,True):
        r=[z for z in rows if z["row"]["strict"]==s]
        x=np.asarray([z["row"]["position"]["x"] for z in r])/model["scale"]
        pred={k:x@w for k,w in model["heads"].items()}
        use={k:set(np.flatnonzero(z>=MARGIN)) for k,z in pred.items()}
        use["iid_matched"]=set(np.argsort(-pred["iid"],kind="stable")[:len(use["strata"])])
        use["natural"]=set()
        use["alternate"]=set(range(len(r)))
        values={k:sum(z[3 if i in picked else 2][0] for i,q in enumerate(r) for z in q["iid"])
                for k,picked in use.items()}
        out[str(int(s))]=dict(menus=len(r),tapes=sum(len(z["iid"]) for z in r),wins=values,
                edits={k:len(z) for k,z in use.items()},disagrees=len(use["strata"]^use["iid_matched"]))
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    f=a.output
    init,pins=base.framework.setup()
    d=dict(seed=SEED,pins=pins,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           job=sha256(Path(__file__).read_bytes()).hexdigest(),files={},coverage={})
    with ProcessPoolExecutor(7,initializer=base.core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            c=list(pool.map(census,keys(fold),chunksize=2))
            d["files"][fold+"_census"]=base.core.write_raw(f.with_suffix(f".{fold}-census.json.gz"),c)
            d["coverage"][fold]={str(int(s)):len({r["seed"] for r in c if r["strict"]==s and r["position"]})
                                 for s in (False,True)}
            print(fold,d["coverage"][fold],flush=True)
            sel=select(c)
            if not sel:
                break
            rows=list(pool.map(label,((fold,r) for r in sel)))
            d["files"][fold+"_labels"]=base.core.write_raw(f.with_suffix(f".{fold}-labels.json.gz"),rows)
            if fold=="fit":
                m=fit(rows)
                path=f.with_suffix(".model.json")
                save(path,m)
                d["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            d[fold]=metrics(rows,m)
            print(d[fold],flush=True)
    save(f,d)


if __name__=="__main__":
    main()
