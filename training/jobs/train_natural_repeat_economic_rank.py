"""Measure transfer from first to repeated naturally executed economic menus."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import KEYS, core, digest
from train_graph_proposal_strata import setup as source_setup
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch

SEEDS={"fit":52247000,"hold":52249000}
BOARDS=60
CAP={"fit":12,"hold":10}
TAPES={"fit":5,"hold":6}
KINDS=("bank","road")
MARGIN=.04


def collect(positions,k,p):
    """The second event must be on a different natural focal turn."""
    q=positions[k]
    if not q or (len(q)==1 and p["turn"]>q[0]["turn"]):
        q.append(p)
    return len(q)==2


def menu(b,v,a,i):
    if a.kind not in KINDS or any(m.kind in ("city","settlement") for m in v.actions):
        return None
    return core.capture(b,v,a,{},i).get(a.kind+">end")


def trace(k,target=None):
    sim=core.source(*k)
    q={x:[] for x in KINDS}
    for i in range(20000):
        if sim.game.winner is not None:
            if target is not None:
                raise ValueError("Menu vanished")
            return {**dict(zip(KEYS,k,strict=True)),"menus":q}
        b,v=sim.decision()
        prior=locked(b)
        a=b.choose(v)
        if v.seat==k[2] and sim.game.active==k[2] and not prior and not locked(b):
            if a.kind in q and len(q[a.kind])<2:
                p=menu(b,v,a,i)
                if p is not None:
                    collect(q,a.kind,p)
            if target is not None and i==target["step"]:
                assert q[a.kind][-1]==target
                return sim,v
        sim.advance(a)
        if target is None and all(len(z)==2 for z in q.values()):
            return {**dict(zip(KEYS,k,strict=True)),"menus":q}
    raise ValueError("Uncompleted source")


def jobs(fold):
    return [(SEEDS[fold]+j,j%6,p,s) for j in range(BOARDS) for p in range(4) for s in (False,True)]


def coverage(rows):
    out={}
    for s in (False,True):
        q=[r for r in rows if r["strict"]==s]
        out[str(int(s))]=dict(sources=len(q),
            first_games={k:sum(bool(r["menus"][k]) for r in q) for k in KINDS},
            repeat_games={k:sum(len(r["menus"][k])==2 for r in q) for k in KINDS},
            repeat_boards={k:len({r["seed"] for r in q if len(r["menus"][k])==2}) for k in KINDS})
    return out


def select(rows,fold):
    out=[]
    for s in (False,True):
        used=set()
        seat_order=Counter()
        for k in KINDS:
            q=[r for r in rows if r["strict"]==s and len(r["menus"][k])==2]
            for _ in range(CAP[fold]//2):
                z=[r for r in q if r["seed"] not in used]
                if not z:
                    return []
                r=min(z,key=lambda r:(seat_order["seat",r["seat"]]+seat_order["order",r["order"]],
                                      sha256(f'{k}/{r["seed"]}/{r["seat"]}'.encode()).digest()))
                used.add(r["seed"])
                seat_order.update([("seat",r["seat"]),("order",r["order"])])
                out.append(dict(**{n:r[n] for n in KEYS},direction=k,positions=r["menus"][k]))
    return out


def tape_ids(r,p,n):
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    return list(range(key*16,key*16+n))


def label(task):
    r,n=task
    out=[]
    for p in r["positions"]:
        s,v=trace(tuple(r[k] for k in KEYS),p)
        moves=[Action(k,tuple(a)) for k,a in p["actions"]]
        assert moves[0].kind==r["direction"] and moves[1].kind=="end" and all(m in v.actions for m in moves)
        s.game.__dict__.pop("dice",None)
        ts=tape_ids(r,p,n)
        out.append(dict(p,tapes=ts,rollouts=[[branch(s,m,t,r["seat"]) for m in moves] for t in ts]))
    return dict(r,positions=out)


def features(p,window,kind):
    # Context gets a window intercept and a window interaction with four base features.
    return p["x"]+([window,*[window*x for x in p["x"][:4]]] if kind=="context" else [])


def heads(data):
    return {k:fit([{"position":dict(p,x=features(p,j,k))} for r in data for j,p in enumerate(r["positions"])
                   if k not in ("first","repeat") or j==int(k=="repeat")])
            for k in ("first","repeat","pooled","context")}


def measure(data,m):
    out={}
    for s in (False,True):
        rr=[r for r in data if r["strict"]==s]
        for j,w in enumerate(("first","repeat")):
            ps=[r["positions"][j] for r in rr]
            q={k:[predict(v,features(p,j,k)) for p in ps] for k,v in m.items()}
            use={k:{i for i,v in enumerate(z) if v>=MARGIN} for k,z in q.items()}
            for k in ("first","repeat","pooled"):
                use[k+"_equal"]=set(sorted(range(len(ps)),key=lambda i:(-q[k][i],i))[:len(use["context"])])
            use.update(natural=set(),always=set(range(len(ps))))
            out[f"{int(s)}_{w}"]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
                edits={k:len(u) for k,u in use.items()},
                different={k:len(v^use["context"]) for k,v in use.items() if k.endswith("_equal")},
                wins={k:sum(t[int(i in u)][0] for i,p in enumerate(ps) for t in p["rollouts"])
                      for k,u in use.items()})
    return out


def configure():
    i,h=source_setup()
    return i,{**h,"repeat_job":digest(Path(__file__)),"capture":digest(Path(core.__file__))}


def run(p,workers):
    i,h=configure()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seeds=SEEDS,pins=h,
           files={},coverage={},scope="conditional terminal diagnostics")
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        for fold in SEEDS:
            rows=list(pool.map(trace,jobs(fold),chunksize=2))
            o["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            o["coverage"][fold]=coverage(rows)
            sel=select(rows,fold)
            print(fold,o["coverage"][fold],len(sel),flush=True)
            if not sel:
                break
            z=list(pool.map(label,((r,TAPES[fold]) for r in sel)))
            o["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}_labels.gz"),z)
            if fold=="fit":
                m=heads(z)
                f=p.with_suffix(".model.json")
                save(f,m)
                o["files"]["model"]=digest(f)
            o[fold]=measure(z,m)
            save(p,o)
            print(fold,o[fold],flush=True)
    save(p,o)


def audit(p):
    o=json.loads(p.read_bytes())
    i,h=configure()
    assert o["pins"]==h and o["seeds"]==SEEDS
    core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    seen,used=set(),set()
    checks=0
    for fold in SEEDS:
        if fold not in o["coverage"]:
            assert fold=="hold"
            break
        rows=read(fold+"_census")
        ks=[tuple(r[k] for k in KEYS) for r in rows]
        assert ks==jobs(fold) and not seen.intersection(k[0] for k in ks)
        seen.update(k[0] for k in ks)
        assert coverage(rows)==o["coverage"][fold]
        sel=select(rows,fold)
        if not sel:
            assert fold not in o
            for s in (False,True):
                r=next(r for r in rows if r["strict"]==s)
                assert trace(tuple(r[k] for k in KEYS))==r
                checks+=1
            break
        z=read(fold+"_labels")
        for r,x in zip(sel,z,strict=True):
            assert {**x,"positions":[{k:v for k,v in p.items() if k not in ("rollouts","tapes")}
                   for p in x["positions"]]}==r
            assert x["positions"][0]["turn"]<x["positions"][1]["turn"]
            for q in x["positions"]:
                assert q["tapes"]==tape_ids(r,q,TAPES[fold]) and not used.intersection(q["tapes"])
                assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==2 and all(
                    w in (0,1) and end>=q["turn"] for w,end in t) for t in q["rollouts"])
                used.update(q["tapes"])
        for s in (False,True):
            r,x=next((r,x) for r,x in zip(sel,z,strict=True) if r["strict"]==s)
            assert label((r,TAPES[fold]))==x
            checks+=2
        if fold=="fit":
            m=read("model")
            assert heads(z)==m
        assert measure(z,m)==o[fold]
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
