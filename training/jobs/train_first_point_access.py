"""Test early legal point-build access as a training signal before a build is affordable."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_choice_tape_rank as base

core=base.core
SEED=46647000
BOARDS=54
HORIZON=8
QUOTA={"fit":16,"hold":14}
TAPES={"fit":6,"hold":8}
POINT=("city","settlement")
AUX_WEIGHT=.25
MARGIN=.04


def capture(bot,v,a,i):
    if any(m.kind in POINT for m in v.actions):
        return None
    return base.capture(bot,v,a,i)


def census(keys):
    s=core.source(*keys)
    for i in range(20000):
        if s.game.winner is not None:
            return {**dict(zip(base.fw.KEYS,keys,strict=True)),"position":None}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            p=capture(b,v,a,i)
            if p is not None:
                return {**dict(zip(base.fw.KEYS,keys,strict=True)),"position":p}
        s.advance(a)
    raise RuntimeError("Unfinished census")


def choose(rows,fold):
    picked=[]
    for strict in (False,True):
        valid=[r for r in rows if r["strict"]==strict and r["position"]]
        c=Counter()
        while c["menus"]<QUOTA[fold]:
            q=[r for r in valid if not c["board",r["seed"]]]
            if not q:
                return []
            def key(r):
                family=tuple(a[0] for a in r["position"]["actions"])
                return (c["family",family],c["seat",r["seat"]]+c["order",r["order"]],
                        sha256(f'{r["seed"]}/{r["seat"]}/{strict}'.encode()).digest())
            r=min(q,key=key)
            family=tuple(a[0] for a in r["position"]["actions"])
            c.update(("menus",("family",family),("board",r["seed"]),("seat",r["seat"]),("order",r["order"])))
            picked.append(r)
    return picked


def observe(v,seat,start,previous):
    if (previous is not None or v.seat!=seat or v.phase!="main" or v.offer is not None
        or not start<=v.turn<=start+HORIZON):
        return previous
    kinds=sorted({a.kind for a in v.actions if a.kind in POINT})
    return [v.turn-start,kinds] if kinds else None


def branch(sim,a,t,seat):
    prior=base.pairs.prior
    s=deepcopy(sim,prior.memory(sim))
    g=s.game
    start=g.turn
    g.dice=prior.dice(t^0x326D59)
    prior.sampled_future(g,t^0x326D3A)
    g.validate(a)
    s.advance(a)
    first=None
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,first]
        b,v=s.decision()
        first=observe(v,seat,start,first)
        s.advance(b.choose(v))
    raise RuntimeError("Unfinished continuation")


def label(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in base.fw.KEYS))
    for i in range(p["step"]+1):
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if i!=p["step"]:
            s.advance(a)
    opts=[Action(k,tuple(args)) for k,args in p["actions"]]
    if v.seat!=r["seat"] or guard or locked(b) or capture(b,v,a,i)!=p or not all(m in v.actions for m in opts):
        raise ValueError("Exact protected menu did not replay")
    tapes=base.pairs.keys(r,n)
    return dict(r,position=dict(p,tapes=tapes,outcomes=[[branch(s,m,t,r["seat"]) for m in opts] for t in tapes]))


def fit(rows):
    x,y,z=[],[],[]
    for r in rows:
        p=r["position"]
        z0=base.triple.inputs(p)
        f=np.vstack((np.zeros_like(z0[0]),z0))
        for i,j in base.PAIRS:
            x.append(f[j]-f[i])
            y.append(np.mean([t[j][0]-t[i][0] for t in p["outcomes"]]))
            z.append(np.mean([int(t[j][2] is not None)-int(t[i][2] is not None) for t in p["outcomes"]]))
    x,y,z=map(np.asarray,(x,y,z))
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.1)
    x=x/scale
    h=x.T@x/len(x)+.35*np.eye(x.shape[1])
    return dict(scale=scale.tolist(),terminal=np.linalg.solve(h,x.T@y/len(x)).tolist(),
                access=np.linalg.solve(h,x.T@z/len(x)).tolist())


def metrics(rows,m):
    report={}
    for strict in (False,True):
        chosen=[r["position"] for r in rows if r["strict"]==strict]
        x=np.stack([base.triple.inputs(p) for p in chosen])/m["scale"]
        terminal=x@m["terminal"]
        access=x@m["access"]
        shaped=terminal+AUX_WEIGHT*access
        mask={i for i,t in enumerate(shaped) if max(t)>=MARGIN}
        matched=set(sorted(range(len(x)),key=lambda i:(-max(terminal[i]),i))[:len(mask)])
        c=Counter()
        for i,p in enumerate(chosen):
            ti,si,ai=(int(np.argmax(t[i]))+1 for t in (terminal,shaped,access))
            picks=dict(natural=0,paid=1,wait=2,terminal=ti if max(terminal[i])>=MARGIN else 0,
                       matched=ti if i in matched else 0,shaped=si if i in mask else 0,
                       access=ai if max(access[i])>=MARGIN else 0)
            c.update(menus=1,different=int(picks["matched"]!=picks["shaped"]))
            for k,j in picks.items():
                c[k+"_edits"]+=int(j!=0)
            for t,y in enumerate(p["outcomes"]):
                c["tapes"]+=1
                c["separated_access"]+=int(len({q[2] is not None for q in y})>1)
                for k,j in picks.items():
                    c[k]+=y[j][0]
                    c[k+("_first" if t<len(p["outcomes"])//2 else "_second")]+=y[j][0]
                    c[k+"_access"]+=int(y[j][2] is not None)
        report[str(int(strict))]=dict(c)
    return report


def gate(m):
    return all(c["different"]>=4 and c["shaped_edits"]>=4 and
               c["shaped"]>=max(c[k] for k in ("natural","paid","wait","terminal","matched","access"))+2 and
               c["shaped_access"]>=c["matched_access"] and
               all(c["shaped"+h]>=c["natural"+h] for h in ("_first","_second")) for c in m.values())


def jobs(fold):
    off={"fit":0,"hold":2000}[fold]
    return [(SEED+off+i,i%6,s,b) for i in range(BOARDS) for s in range(4) for b in (False,True)]


def setup():
    init,pins=base.fw.setup()
    pins["job_access"]=sha256(Path(__file__).read_bytes()).hexdigest()
    pins["menu"]=sha256(Path(base.__file__).read_bytes()).hexdigest()
    return init,pins


def coverage(rows):
    return {str(int(s)):len({r["seed"] for r in rows if r["strict"]==s and r["position"]}) for s in (False,True)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
                tapes=TAPES,quota=QUOTA,horizon=HORIZON,aux_weight=AUX_WEIGHT,files={},coverage={},pins=pins,gate=False)
    def raw(name,rows):
        report["files"][name]=core.write_raw(p.with_suffix(f".{name}.json.gz"),rows)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=3))
            raw(fold+"-census",rows)
            report["coverage"][fold]=coverage(rows)
            plan=choose(rows,fold)
            print(fold,report["coverage"][fold],len(plan),flush=True)
            if not plan:
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in plan)))
            raw(fold+"-labels",data)
            if fold=="fit":
                m=fit(data)
                path=p.with_suffix(".model.json")
                save(path,m)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(data,m)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
    report["decision"]=("Queue full-game validation" if report["gate"] else
                        "No advancement from conditional diagnostic" if "hold" in report else
                        "Insufficient independent menu support")
    save(p,report)


if __name__=="__main__":
    main()
