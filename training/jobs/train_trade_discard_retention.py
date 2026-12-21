"""Rank literal incoming trades by exposure and discard-resilient recipes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from math import comb
from pathlib import Path
from subprocess import check_output

from simulator import Action, COSTS, available_road_sites
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_incoming_point_funding import site_counts
from train_incoming_response_rank import realize
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
from train_paid_order_rank import initialize,match_budget
import train_point_passage_rank as fw

SEED=53447000
BOARDS=84
KEYS=fw.KEYS
MARGIN=.04
ARMS=("plain","size","retention")
KINDS=("city","settlement","road","buy")


def group(p):
    return p["actions"][0][0]


@lru_cache(maxsize=8192)
def retention(hand,recipe):
    """Uniform retained subset and best-case allowance for an already funded recipe."""
    total=sum(hand)
    if any(n<c for n,c in zip(hand,recipe,strict=True)):
        return (0.,0)
    if total<=7:
        return (1.,1)
    keep=total-total//2
    if sum(recipe)>keep:
        return (0.,0)
    def count(i,n):
        if i==len(hand):
            return int(n==0)
        return sum(comb(hand[i],k)*count(i+1,n-k)
                   for k in range(recipe[i],min(hand[i],n)+1))
    return (count(0,keep)/comb(total,keep),1)


def exposure(hand,enabled,risk):
    size=sum(hand)
    risk_features=[int(size>7),risk*(size//2)/8 if size>7 else 0.]
    outcome=[]
    for k,ok in zip(KINDS,enabled,strict=True):
        recipe=COSTS[k]
        chance,best=retention(hand,recipe) if ok else (0.,0)
        now=int(ok and all(h>=c for h,c in zip(hand,recipe,strict=True)))
        outcome.extend((risk*(now-chance),risk*(now-best)))
    return risk_features,outcome


def capture(bot,v,a,i,_seed):
    p=v.seat
    if v.offer is None or v.offer.maker!=v.turn%4 or not 3<=v.scores[p]<=8 or a.kind not in ("accept","reject"):
        return None
    row=next(iter(realize(bot,v,a,{},i).values()),None)
    if not row:
        return None
    q=v.offer
    post=tuple(n+g-t for n,g,t in zip(v.hand,q.give,q.take,strict=True))
    if max(sum(post),sum(v.hand))<=7:
        return None
    # Only players between the maker and focal seat roll again before the
    # focal main phase. Include the focal pre-main roll itself.
    upcoming=(p-q.maker)%4
    assert 1<=upcoming<=3
    risk=1-(5/6)**upcoming
    city,settle=site_counts(v)
    enabled=(city>0,settle>0,bool(available_road_sites(v.buildings,v.roads,p)),v.development_remaining>0)
    plain=row["x"] # prior response features, already include a hand-to-seven flag
    left,right=(tuple(v.hand),post) if a.kind=="reject" else (post,tuple(v.hand))
    siz,ret=zip(*(exposure(h,enabled,risk) for h in (left,right)),strict=True)
    def delta(a,b): return [j-i for i,j in zip(a,b,strict=True)]
    return dict(row,size=[upcoming/3,*delta(*siz)],retention=delta(*ret),
                templates=list(enabled),hands=[list(left),list(right)])


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    for i in range(20000):
        if s.game.winner is not None:
            break
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            q=capture(b,v,a,i,keys[0])
            if q:
                if target is not None:
                    assert q==target
                    return s,v
                return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":q}}
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Missing requested menu or unfinished source")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{}}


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


def vector(p,k):
    return p["x"]+({"plain":[],"size":p["size"],"retention":p["size"]+p["retention"]}[k])


def fit_heads(rows):
    return {k:fit([{"position":dict(r["position"],x=vector(r["position"],k))} for r in rows]) for k in ARMS}


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[predict(m[k],vector(p,k)) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(q) if v>=MARGIN} for k,q in values.items()}
        for k in ("plain","size"):
            edit[k+"_equal"]=match_budget(ps,values[k],edit["retention"])
        edit.update(natural=set(),always=set(range(len(ps))))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            signal={k:sum(any(p[k]) for p in ps) for k in ("size","retention")},
            cells={g:sum(group(p)==g for p in ps) for g in sorted({group(p) for p in ps})},
            edits={k:len(v) for k,v in edit.items()},
            different={k:len(edit["retention"]^edit[k]) for k in ("plain_equal","size_equal")},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                for t in p["rollouts"][j*len(p["tapes"])//2:(j+1)*len(p["tapes"])//2]) for j in (0,1)]
                for k,v in edit.items()})
    return out


def gate(held):
    for d in held.values():
        w=d["wins"]
        v=w["retention"]
        if min(d["different"].values())<2 or any(v[i]<w["natural"][i] for i in (0,1)):
            return False
        if any(sum(v)<sum(value)+2 for k,value in w.items() if k!="retention"):
            return False
    return True


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    i,h=fw.setup()
    return i,{**h,"trade_discard_retention":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
           scope="conditional diagnostic",files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=i) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(trace,fw.clock.fw.jobs(fold),chunksize=2))
            o["files"][fold+"_census"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            o["coverage"][fold]=fw.clock.fw.coverage(rows)
            sel=fw.clock.fw.select(rows,fold)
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
        sel=fw.clock.fw.select(rows,fold)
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
            r,x=next((r,x) for r,x in zip(sel,z,strict=True) if r["strict"]==strict)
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
