"""Partially pool comparable ranker slopes across paid move pairs."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
from train_expert_disagreement import locked
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_point_passage_rank as fw
import train_paid_order_rank as ref

SEED=53147000
BOARDS=84
KEYS=fw.KEYS
GROUPS=("bank/buy","bank/road","buy/road")
QUOTA={"fit":12,"hold":8}
ARMS=("shared","offset","partial")
MARGIN=.04
initialize=ref.initialize


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None:
            break
        b,v=s.decision()
        keep=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not keep and not locked(b):
            p=ref.capture(b,v,a,i,keys[0])
            if p:
                g=ref.group(p)
                if target is not None and i==target["step"]:
                    assert p==target and g not in found
                    return s,v
                found.setdefault(g,p)
                if target is None and len(found)==len(GROUPS):
                    return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Missing prefix or unfinished source")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":found}


def select(rows,fold):
    """Balance paid groups and markets; use each board at most once per market."""
    result=[]
    for strict in (False,True):
        pool={g:[r for r in rows if r["strict"]==strict and g in r["menus"]] for g in GROUPS}
        boards=set()
        for g in sorted(GROUPS,key=lambda g:(len({r["seed"] for r in pool[g]}),g)):
            counts=Counter()
            for _ in range(QUOTA[fold]):
                avail=[r for r in pool[g] if r["seed"] not in boards]
                if not avail:
                    return []
                r=min(avail,key=lambda r:(counts["seat",r["seat"]]+counts["order",r["order"]],
                            sha256(f'{g}/{r["seed"]}/{r["seat"]}'.encode()).digest()))
                boards.add(r["seed"])
                counts.update([("seat",r["seat"]),("order",r["order"])])
                result.append({**{k:r[k] for k in KEYS},"bucket":g,"position":r["menus"][g]})
    return result


def labels(task):
    r,n=task
    p=r["position"]
    s,v=trace(tuple(r[k] for k in KEYS),p)
    moves=[Action(k,tuple(a)) for k,a in p["actions"]]
    assert len(moves)==2 and all(m in v.actions for m in moves)
    s.game.__dict__.pop("dice",None)
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    ts=list(range(key*16,key*16+n))
    return dict(r,position=dict(p,tapes=ts,rollouts=[[branch(s,m,t,r["seat"]) for m in moves] for t in ts]))



def design(p,center,scale,head):
    x=(np.asarray(p["x"])-center)/scale
    mapped=[1.,*x]
    if head!="shared":
        g=ref.group(p)
        mapped.extend(float(g==key) for key in GROUPS)
        if head=="partial":
            for key in GROUPS:
                mapped.extend(x*(g==key))
    return np.asarray(mapped)


def fit_heads(rows):
    positions=[r["position"] for r in rows]
    x=np.asarray([p["x"] for p in positions])
    center=x.mean(axis=0)
    scale=np.maximum(.1,x.std(axis=0))
    y=np.asarray([np.mean([b[0]-a[0] for a,b in p["rollouts"]]) for p in positions])
    heads={}
    for head in ARMS:
        z=np.asarray([design(p,center,scale,head) for p in positions])
        reg=[.0875]+[.35]*len(center)
        if head!="shared":
            reg.extend([.35]*len(GROUPS))
        if head=="partial":
            reg.extend([1.4]*(len(GROUPS)*len(center)))
        w=np.linalg.solve(z.T@z/len(y)+np.diag(reg),z.T@y/len(y))
        heads[head]=w.tolist()
    return dict(center=center.tolist(),scale=scale.tolist(),heads=heads)


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[float(design(p,m["center"],m["scale"],k)@m["heads"][k]) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(vs) if v>=MARGIN} for k,vs in values.items()}
        for k in ("shared","offset"):
            edit[k+"_equal"]=ref.match_budget(ps,values[k],edit["partial"])
        edit.update(natural=set(),always=set(range(len(ps))))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            cells=dict(Counter(ref.group(p) for p in ps)),
            edits={k:len(v) for k,v in edit.items()},
            different={k:len(edit["partial"]^edit[k]) for k in ("shared_equal","offset_equal")},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                 for t in p["rollouts"][h*len(p["tapes"])//2:(h+1)*len(p["tapes"])//2]) for h in (0,1)]
                 for k,v in edit.items()} )
    return out


def gate(held):
    return all(min(d["different"].values())>=2 and
               min(v-u for v,u in zip(d["wins"]["partial"],d["wins"]["natural"],strict=True))>=0 and
               all(sum(d["wins"]["partial"])>=sum(w)+2 for k,w in d["wins"].items() if k!="partial")
               for d in held.values())


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    fw.clock.fw.QUOTA=QUOTA
    fw.clock.fw.BUCKETS=GROUPS
    i,h=fw.setup()
    return i,{**h,"paid_group_pool":digest(Path(__file__)),
              "paid_order_source":digest(Path(ref.__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
           scope="conditional diagnostic",files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=i) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(trace,fw.clock.fw.jobs(fold),chunksize=2))
            o["files"][fold+"_census"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            o["coverage"][fold]=fw.clock.fw.coverage(rows)
            sel=select(rows,fold)
            print(fold,o["coverage"][fold],len(sel),flush=True)
            if not sel:
                break
            z=list(pool.map(labels,((r,fw.TAPES[fold]) for r in sel)))
            o["files"][fold+"_labels"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_labels.gz"),z)
            if fold=="fit":
                m=fit_heads(z)
                f=p.with_suffix(".model.json")
                save(f,m)
                o["files"]["model"]=digest(f)
            o[fold]=measure(z,m)
            if fold=="hold":
                o["gate"]=gate(o[fold])
            save(p,o)
            print(fold,o[fold],flush=True)
    save(p,o)


def audit(p):
    o=json.loads(p.read_bytes())
    i,h=setup()
    assert (o["seed"],o["pins"])==(SEED,h)
    initialize(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    seen,used=set(),set()
    checks=0
    for fold in ("fit","hold"):
        if fold not in o["coverage"]:
            assert not o["gate"]
            break
        rows=read(fold+"_census")
        keys=[tuple(r[k] for k in KEYS) for r in rows]
        assert keys==fw.clock.fw.jobs(fold) and not seen.intersection(k[0] for k in keys)
        seen.update(k[0] for k in keys)
        assert fw.clock.fw.coverage(rows)==o["coverage"][fold]
        sel=select(rows,fold)
        if not sel:
            assert not o["gate"]
            break
        z=read(fold+"_labels")
        for r,x in zip(sel,z,strict=True):
            q=x["position"]
            assert {**x,"position":{k:q[k] for k in r["position"]}}==r
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+q["step"]
            assert q["tapes"]==list(range(key*16,key*16+fw.TAPES[fold])) and not used.intersection(q["tapes"])
            assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==2 and all(
                w in (0,1) and end>=q["turn"] for w,end in t) for t in q["rollouts"])
            used.update(q["tapes"])
        for strict in (False,True):
            for g in GROUPS:
                r,x=next((r,x) for r,x in zip(sel,z,strict=True) if r["strict"]==strict and r["bucket"]==g)
                assert labels((r,fw.TAPES[fold]))==x
                checks+=1
        if fold=="fit":
            m=read("model")
            assert fit_heads(z)==m
        assert measure(z,m)==o[fold]
        if fold=="hold":
            assert gate(o[fold])==o["gate"]
    d=dict(passed=True,exact_replays=checks,boards=len(seen),branches=2*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
