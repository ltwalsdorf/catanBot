"""Rank mutually exclusive mature development-card plays from progress context."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_certified_finish import advance, initial
from planning_economy_beam import access
from simulator import Action, COSTS, Game, covers, longest_road
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_point_passage_rank as fw

SEED=52447000
BOARDS=72
DEV=("knight","roads","plenty","monopoly")
KEYS=fw.KEYS
MARGIN=.04
ARMS=("plain","age","progress")


def progress(v,m):
    s=v.seat
    n=initial(v)
    if m.kind in ("plenty","monopoly"):
        n=advance(n,s,v.board,m)
    city=(s,1) in n.buildings and n.buildings.count((s,2))<4
    settlement=n.buildings.count((s,1))<5 and bool(access(n.buildings,n.roads,s))
    knights=list(v.knights_played)
    knights[s]+=int(m.kind=="knight")
    holder=Game.award(knights,3,v.army_award)
    r=max(5,max(longest_road(n.buildings,n.roads,j) for j in range(4) if j!=s)+1)
    own=longest_road(n.buildings,n.roads,s)
    point=[int(city and covers(n.hand,COSTS["city"])),
           int(settlement and covers(n.hand,COSTS["settlement"]))]
    return [*point,sum(n.hand)/12,int(holder==s),int(m.kind=="roads" and r-2<=own<r)]


def capture(b,v,a,i):
    if (v.phase!="main" or v.offer is not None or a.kind not in DEV or a not in v.actions
        or not 3<=v.scores[v.seat]<=8 or max(v.scores)>=9):
        return None
    choices=[m for m in v.actions if m.kind in DEV and m.kind!=a.kind]
    if not choices:
        return None
    vals={m:b.score(v,m) for m in v.actions}
    if max(vals.values())>=100:
        return None
    alt=max(choices,key=lambda m:(vals[m],m.kind,m.args))
    side=[(k,v.turn-t) for k,t in v.development if t<v.turn and k in DEV]
    def stock(m):
        ages=[d for k,d in side if k==m.kind]
        return [len(ages)/4,min(32,max(ages))/32]
    x=[v.turn/100,v.scores[v.seat]/10,max(v.scores[j] for j in range(4) if j!=v.seat)/10,
       sum(v.hand)/12,(vals[alt]-vals[a])/12,
       *(int(alt.kind==k)-int(a.kind==k) for k in DEV)]
    delta=lambda z:[j-i for i,j in zip(z(a),z(alt),strict=True)]
    return dict(step=i,turn=v.turn,actions=[[m.kind,list(m.args)] for m in (a,alt)],
                x=x,age=delta(stock),progress=delta(lambda m:progress(v,m)))


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    for i in range(20000):
        if s.game.winner is not None:
            if target is not None:
                raise ValueError("Replay missed the target")
            return {**dict(zip(KEYS,keys,strict=True)),"menus":{}}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and s.game.active==keys[2] and not guard and not locked(b):
            p=capture(b,v,a,i)
            if p is not None:
                if target is not None:
                    assert p==target
                    return s,v
                return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p}}
        s.advance(a)
    raise ValueError("Unfinished source")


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
    return p["x"]+(p["age"] if k!="plain" else [])+(p["progress"] if k=="progress" else [])


def fit_heads(rows):
    return {k:fit([{"position":dict(r["position"],x=vector(r["position"],k))} for r in rows]) for k in ARMS}


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[predict(m[k],vector(p,k)) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(q) if v>=MARGIN} for k,q in values.items()}
        for k in ("plain","age"):
            edit[k+"_equal"]=set(sorted(range(len(ps)),key=lambda i:(-values[k][i],i))[:len(edit["progress"])])
        edit.update(natural=set(),always=set(range(len(ps))))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            signal={k:sum(any(p[k]) for p in ps) for k in ("age","progress")},
            edits={k:len(v) for k,v in edit.items()},
            different={k:len(edit["progress"]^edit[k]) for k in ("plain_equal","age_equal")},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                for t in p["rollouts"][j*len(p["tapes"])//2:(j+1)*len(p["tapes"])//2]) for j in (0,1)]
                for k,v in edit.items()})
    return out


def gate(held):
    for d in held.values():
        w=d["wins"]
        v=w["progress"]
        if min(d["different"].values())<2 or any(v[i]<w["natural"][i] for i in (0,1)):
            return False
        if any(sum(v)<sum(value)+2 for k,value in w.items() if k!="progress"):
            return False
    return True


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    i,h=fw.setup()
    return i,{**h,"competing_dev":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
           scope="conditional diagnostic",files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=fw.clock.core.core.init,initargs=i) as pool:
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
    fw.clock.core.core.init(*i)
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
