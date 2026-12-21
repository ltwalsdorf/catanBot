"""Calibrate a balanced legal bank/road/end ranker to first-menu prevalence."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import gzip
import json

import numpy as np
from simulator import Action
import train_coverage_first_rank as core
from train_expert_disagreement import locked
from train_graph_proposal_strata import setup
from train_menu_relative_rank import tapes
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch

SEED=51147000
BOARDS=84
FIT_PER_DIR=6
N_DIRS=3
HOLD=16
TAPES={"fit":6,"hold":8}
MARGIN=.045
KINDS={"bank","road","end"}
KEYS=("seed","order","seat","strict")


def menu(bot,v,a,i):
    if (a.kind not in KINDS or v.phase!="main" or v.offer is not None
        or any(b.kind in ("city","settlement") for b in v.actions)
        or not any(b.kind in KINDS and b.kind!=a.kind for b in v.actions)):
        return None
    choices=core.capture(bot,v,a,{},i)
    pool=[(k,q) for k,q in choices.items() if q["actions"][1][0] in KINDS]
    if not pool:
        return None
    k,q=max(pool,key=lambda item:(item[1]["x"][-1],item[0]))
    return {**q,"direction":k}


def trace(keys,target=None):
    s=core.source(*keys)
    c=Counter()
    first=None
    for i in range(20000):
        if s.game.winner is not None:
            if target is not None:
                raise ValueError("Replay terminated before menu")
            return {**dict(zip(KEYS,keys,strict=True)),"first":first,"counts":dict(c)}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            q=menu(b,v,a,i)
            if q is not None:
                if target is not None:
                    assert q==target
                    return s,v,a
                if first is None:
                    first=q
                c[q["direction"]]+=1
        s.advance(a)
    raise ValueError("Unfinished trajectory")


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def coverage(rows):
    z={}
    for strict in (False,True):
        rs=[r for r in rows if r["strict"]==strict]
        c=Counter()
        for r in rs:
            c.update(r["counts"])
        firsts=Counter(r["first"]["direction"] for r in rs if r["first"])
        z[str(int(strict))]=dict(games=len(rs),first=dict(firsts),all=dict(c),
                                boards={k:len({r["seed"] for r in rs if
                                    r["first"] and r["first"]["direction"]==k}) for k in firsts})
    return z


def choose_directions(cover):
    m=[cover[str(s)]["boards"] for s in (0,1)]
    common={k for k in m[0].keys()&m[1].keys() if min(x[k] for x in m)>=FIT_PER_DIR}
    return sorted(common,key=lambda k:(-min(x[k] for x in m),k))[:N_DIRS]


def select(rows,fold,directions):
    out=[]
    for s in (False,True):
        rs=[r for r in rows if r["strict"]==s and r["first"] and r["first"]["direction"] in directions]
        rs.sort(key=lambda r:sha256(f"{r['seed']}/{r['seat']}".encode()).digest())
        used=set()
        targets=[(k,FIT_PER_DIR) for k in directions] if fold=="fit" else [(None,HOLD)]
        for k,n in targets:
            chosen=[]
            for r in rs:
                if r["seed"] not in used and (k is None or r["first"]["direction"]==k):
                    used.add(r["seed"])
                    chosen.append({**{j:r[j] for j in KEYS},"position":r["first"]})
                    if len(chosen)==n:
                        break
            if len(chosen)!=n:
                return []
            out+=chosen
    return out


def label(task):
    r,n=task
    p=r["position"]
    s,v,a=trace(tuple(r[k] for k in KEYS),p)
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    assert b in v.actions and b!=a
    ts=tapes(r,n)
    return {**r,"position":{**p,"tapes":ts,
             "rollouts":[[branch(s,z,t,r["seat"]) for z in (a,b)] for t in ts]}}


def weights(rows,cover,weighted):
    cell=lambda r:(str(int(r["strict"])),r["position"]["direction"])
    n=Counter(cell(r) for r in rows)
    f={k:cover[k[0]]["first"][k[1]] for k in n}
    norms={s:sum(v for k,v in f.items() if k[0]==s) for s in ("0","1")}
    w=np.asarray([f[cell(r)]/norms[cell(r)[0]]/n[cell(r)] if weighted else 1 for r in rows])
    return w/w.sum()


def fit(rows,cover):
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([np.mean([b[0]-a[0] for a,b in r["position"]["rollouts"]]) for r in rows])
    scale=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    u=x/scale
    m={}
    for k in ("balanced","prevalence"):
        w=weights(rows,cover,k=="prevalence")
        m[k]=np.linalg.solve((u.T*w)@u+.65*np.eye(u.shape[1]),u.T@(w*y)).tolist()
    return dict(scale=scale.tolist(),heads=m)


def stats(rows,m):
    out={}
    for s in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==s]
        u=np.asarray([q["x"] for q in ps])/m["scale"]
        score={k:u@v for k,v in m["heads"].items()}
        pick={k:set(np.flatnonzero(v>=MARGIN)) for k,v in score.items()}
        pick["equal_edit"]=set(np.argsort(-score["balanced"],kind="stable")[:len(pick["prevalence"])])
        pick.update(natural=set(),fixed=set(range(len(ps))))
        out[str(int(s))]=dict(menus=len(ps),tapes=sum(len(q["tapes"]) for q in ps),
            directions=dict(Counter(q["direction"] for q in ps)),
            wins={k:sum(pair[int(i in mask)][0] for i,q in enumerate(ps) for pair in q["rollouts"])
                  for k,mask in pick.items()},
            edits={k:len(mask) for k,mask in pick.items()},
            different=len(pick["equal_edit"]^pick["prevalence"]))
    return out


def gate(m):
    return all(z["different"]>=2 and z["wins"]["prevalence"]>=
               max(v for k,v in z["wins"].items() if k!="prevalence")+2 for z in m.values())


def pins():
    ini,h=setup()
    return ini,{**h,"source":digest(Path(__file__)),"menu":digest(Path(core.__file__))}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def run(p,workers):
    init,h=pins()
    r=dict(seed=SEED,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           boards=BOARDS,pins=h,coverage={},files={},gate=False)
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(trace,jobs(fold),chunksize=2))
            r["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            r["coverage"][fold]=coverage(rows)
            if fold=="fit":
                r["directions"]=choose_directions(r["coverage"][fold])
            q=r["directions"]
            plan=select(rows,fold,q) if len(q)==N_DIRS else []
            print(fold,r["coverage"][fold],q,len(plan),flush=True)
            if not plan:
                r["decision"]=f"{fold}: board-disjoint first-menu coverage below gate"
                break
            z=list(pool.map(label,((x,TAPES[fold]) for x in plan),chunksize=1))
            r["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),z)
            if fold=="fit":
                m=fit(z,r["coverage"][fold])
                mp=p.with_suffix(".model.json")
                save(mp,m)
                r["files"]["model"]=digest(mp)
            r[fold]=stats(z,m)
            print(fold,r[fold],flush=True)
            if fold=="hold":
                r["gate"]=gate(r[fold])
                r["decision"]="Queue untouched full games" if r["gate"] else "No advancement"
            save(p,r)
    save(p,r)


def audit(p):
    r=json.loads(p.read_bytes())
    ini,h=pins()
    assert r["pins"]==h
    core.core.init(*ini)
    paths={}
    for k,v in r["files"].items():
        f=p.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz")
        assert digest(f)==v
        paths[k]=f
    def read(k):
        return json.loads(gzip.decompress(paths[k].read_bytes()))
    boards,ts=set(),set()
    checks=0
    for fold in ("fit","hold"):
        key=fold+"_census"
        if key not in paths:
            assert fold=="hold" and not r["gate"]
            break
        rows=read(key)
        ks=[tuple(x[k] for k in KEYS) for x in rows]
        assert ks==jobs(fold) and not boards.intersection(k[0] for k in ks)
        boards.update(k[0] for k in ks)
        cover=coverage(rows)
        assert cover==r["coverage"][fold]
        if fold=="fit":
            assert choose_directions(cover)==r["directions"]
        plan=select(rows,fold,r["directions"]) if len(r["directions"])==N_DIRS else []
        if not plan:
            assert not r["gate"] and fold+"_labels" not in paths
            for s in (False,True):
                x=max((v for v in rows if v["strict"]==s),key=lambda v:sum(v["counts"].values()))
                assert trace(tuple(x[k] for k in KEYS))==x
                checks+=1
            break
        data=read(fold+"_labels")
        cells=set()
        for x,y in zip(plan,data,strict=True):
            q=y["position"]
            assert {**y,"position":{k:v for k,v in q.items() if k not in ("tapes","rollouts")}}==x
            assert q["tapes"]==tapes(x,TAPES[fold]) and not ts.intersection(q["tapes"])
            assert len(q["rollouts"])==len(q["tapes"]) and all(len(pair)==2 and
                all(o[0] in (0,1) and o[1]>=q["turn"] for o in pair) for pair in q["rollouts"])
            ts.update(q["tapes"])
            cell=x["strict"],q["direction"]
            if cell not in cells:
                assert label((x,TAPES[fold]))==y
                checks+=1
                cells.add(cell)
        if fold=="fit":
            m=json.loads(paths["model"].read_bytes())
            assert fit(data,cover)==m
        assert stats(data,m)==r[fold]
        if fold=="hold":
            assert gate(r[fold])==r["gate"]
    d=dict(passed=True,exact_replays=checks,boards=len(boards),branches=2*len(ts),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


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
