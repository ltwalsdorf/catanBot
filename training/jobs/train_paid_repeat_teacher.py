"""Can paired later paid-action corrections improve first-choice labels?"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_recent_pooled_economic_rank import dice,memory,sampled_future
import train_point_passage_rank as fw
import train_paid_order_rank as ref

SEED=53347000
BOARDS=84
KEYS=fw.KEYS
GROUPS=("bank/buy","bank/road","buy/road")
QUOTA={"fit":8,"hold":6}
ARMS=("natural_labels","repeat_teacher")
MARGIN=.04
initialize=ref.initialize


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    first,found={},{}
    pinned=None
    for i in range(20000):
        if s.game.winner is not None:
            break
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=ref.capture(bot,v,a,i,keys[0])
            if p:
                g=ref.group(p)
                if g not in first:
                    first[g]=p
                    if target is not None and i==target["step"]:
                        assert p=={k:target[k] for k in p}
                        original=s.game.__dict__.pop("dice",None)
                        try:
                            pinned=deepcopy(s,memory(s))
                        finally:
                            s.game.dice=original
                elif g not in found and first[g]["turn"]<p["turn"]:
                    found[g]={**first[g],"repeat":p}
                    if target is not None and target["step"]==first[g]["step"]:
                        assert found[g]==target
                        return pinned
                    if target is None and len(found)==len(GROUPS):
                        return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Missing paid repeat or unfinished source")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":found}


def play(s,a,key,seat,group,start,teacher):
    branch=deepcopy(s,memory(s))
    g=branch.game
    g.dice=dice(key^0x326D59)
    sampled_future(g,key^0x326D3A)
    g.validate(a)
    branch.advance(a)
    switched=0
    for i in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,switched]
        bot,v=branch.decision()
        guard=locked(bot)
        natural=bot.choose(v)
        if (teacher and not switched and v.seat==seat and v.turn>start and
            not guard and not locked(bot)):
            p=ref.capture(bot,v,natural,i,key)
            if p and ref.group(p)==group:
                k,args=p["actions"][1]
                natural=Action(k,tuple(args))
                g.validate(natural)
                switched=1
        branch.advance(natural)
    raise ValueError("Unfinished continuation")


def labels(task):
    r,n=task
    p=r["position"]
    s=trace(tuple(r[k] for k in KEYS),p)
    moves=[Action(k,tuple(a)) for k,a in p["actions"]]
    assert len(moves)==2
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    ts=list(range(key*16,key*16+n))
    return dict(r,position=dict(p,tapes=ts,rollouts=[
        [play(s,m,t,r["seat"],r["bucket"],p["turn"],teacher)
         for teacher in (False,True) for m in moves] for t in ts]))


def fit_heads(rows):
    def data(r,enriched):
        p=r["position"]
        pairs=[[[.5*(t[j][0]+t[j+2][0]) if enriched else t[j][0],t[j][1]]
                for j in (0,1)] for t in p["rollouts"]]
        return dict(position=dict(x=p["x"],rollouts=pairs))
    return {k:fit([data(r,k=="repeat_teacher") for r in rows]) for k in ARMS}


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[predict(m[k],p["x"]) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(vs) if v>=MARGIN} for k,vs in values.items()}
        edit["equal_natural_labels"]=ref.match_budget(ps,values["natural_labels"],edit["repeat_teacher"])
        edit.update(natural=set(),always=set(range(len(ps))))
        w={}
        for teacher in (0,1):
            w[str(teacher)]={k:[sum(t[teacher*2+int(i in v)][0] for i,p in enumerate(ps)
                    for t in p["rollouts"][h*len(p["tapes"])//2:(h+1)*len(p["tapes"])//2])
                    for h in (0,1)] for k,v in edit.items()}
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            cells=dict(Counter(ref.group(p) for p in ps)),
            edits={k:len(v) for k,v in edit.items()},wins=w,
            different=len(edit["repeat_teacher"]^edit["equal_natural_labels"]),
            repeat_fires=[sum(t[j][2] for p in ps for t in p["rollouts"]) for j in (2,3)])
    return out


def gate(held):
    for d in held.values():
        if d["different"]<2:
            return False
        for w in d["wins"].values():
            v=w["repeat_teacher"]
            if min(a-b for a,b in zip(v,w["natural"],strict=True))<0 or any(
                sum(v)<sum(z)+2 for k,z in w.items() if k!="repeat_teacher"):
                return False
    return True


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


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    fw.clock.fw.QUOTA=QUOTA
    fw.clock.fw.BUCKETS=GROUPS
    i,h=fw.setup()
    return i,{**h,"paid_repeat_teacher":digest(Path(__file__)),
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
            assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==4 and all(
                w in (0,1) and end>=q["turn"] and switched in (0,1) for w,end,switched in t)
                and t[0][2]==t[1][2]==0 for t in q["rollouts"])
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
    d=dict(passed=True,exact_replays=checks,boards=len(seen),branches=4*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
