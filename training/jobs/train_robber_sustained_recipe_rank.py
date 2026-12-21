"""Nominate same-victim robber hexes by sustained public recipe production."""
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
from train_knight_production_release import receipt
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
from train_same_victim_recipe_denial import recipes
from dataclasses import replace

SEEDS={"fit":52347000,"hold":52349000}
BOARDS=60
CAP={"fit":14,"hold":12}
TAPES={"fit":5,"hold":6}
MARGIN=.04


def throughput(income, goals):
    """Maximum renewable rate across visible legal public point recipes."""
    return max((min(n/c for n,c in zip(income,cost,strict=True) if c) for cost in goals),default=0.)


def production(v,tile):
    z=[0]*5
    for n in range(2,13):
        if n==7:
            continue
        for j,p in enumerate(receipt(v,n,tile)):
            z[j]+=(6-abs(n-7))*p
    return z


def shortlist(v,a,rows):
    # Rows are (move, occurrence rate, own rate, renewable point recipe rate).
    fixed=next(r for r in rows if r[0]==a)
    plausible=[r for r in rows if r[2]>=fixed[2] and r[1]<=fixed[1]+3]
    nominal=min(plausible,key=lambda r:(r[1]-.85*r[2],r[0]!=a,r[0].args[0]))
    special=min(plausible,key=lambda r:(r[3],r[1]-.85*r[2],r[0]!=a,r[0].args[0]))
    if special[0] in (a,nominal[0]) or special[3]+.25>min(fixed[3],nominal[3]):
        return None
    return fixed,nominal,special


def capture(b,v,a,i,counts):
    if v.phase!="robber" or a.kind!="robber" or v.scores[v.seat]>=9 or a not in v.actions:
        return None
    _,rival=a.args
    if rival is None or v.scores[rival]<4:
        return None
    opts=[m for m in v.actions if m.kind=="robber" and m.args[1]==rival]
    if len(opts)<2:
        return None
    counts["same_victim"]+=1
    goals=recipes(v,rival)
    if not goals:
        return None
    counts["point_recipe"]+=1
    r=replace(v,seat=rival)
    rows=[]
    for m in opts:
        t=m.args[0]
        income=production(r,t)
        rows.append((m,sum(income),sum(production(v,t)),throughput(income,goals)))
    q=shortlist(v,a,rows)
    if q is None:
        return None
    counts["different_recipe"]+=1
    def vec(k):
        m,rate,own,recipe=k
        return [v.turn/100,v.scores[v.seat]/10,v.scores[rival]/10,v.hand_sizes[rival]/12,
                ((rival-v.seat)%4)/4,len(goals)/2,(q[0][1]-rate)/36,(own-q[0][2])/36,
                (q[0][3]-recipe)/12,(b.score(v,m)-b.score(v,a))/12]
    return dict(turn=v.turn,step=i,actions=[core.packed(x[0]) for x in q], x=[vec(x) for x in q[1:]])


def trace(keys,target=None):
    s=core.source(*keys)
    c=Counter()
    for i in range(20000):
        if s.game.winner is not None:
            if target is not None:
                raise ValueError("Replay lost menu")
            return {**dict(zip(KEYS,keys,strict=True)),"position":None,"counts":dict(c)}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            p=capture(b,v,a,i,c)
            if p:
                if target is not None:
                    assert p==target
                    return s,v
                return {**dict(zip(KEYS,keys,strict=True)),"position":p,"counts":dict(c)}
        s.advance(a)
    raise ValueError("Uncompleted source")


def jobs(f):
    return [(SEEDS[f]+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def summary(rows):
    out={}
    for s in (False,True):
        q=[r for r in rows if r["strict"]==s]
        c=Counter()
        for r in q:
            c.update(r["counts"])
        z=[r for r in q if r["position"]]
        out[str(int(s))]=dict(sources=len(q),funnel=dict(c),games=len(z),boards=len({r["seed"] for r in z}))
    return out


def select(rows,f):
    out=[]
    for s in (False,True):
        q=sorted((r for r in rows if r["strict"]==s and r["position"]),
                 key=lambda r:sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest())
        used=set()
        for r in q:
            if r["seed"] not in used:
                used.add(r["seed"])
                out.append(r)
            if len(used)==CAP[f]:
                break
        if len(used)<CAP[f]:
            return []
    return out


def key(r,p):
    return ((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]


def label(job):
    r,n=job
    p=r["position"]
    s,v=trace(tuple(r[k] for k in KEYS),p)
    a=[Action(k,tuple(z)) for k,z in p["actions"]]
    assert all(m in v.actions and m.args[1]==a[0].args[1] for m in a) and a[2] not in a[:2]
    s.game.__dict__.pop("dice",None)
    ts=list(range(key(r,p)*16,key(r,p)*16+n))
    return dict(r,position=dict(p,tapes=ts,rollouts=[[branch(s,m,t,r["seat"]) for m in a] for t in ts]))


def heads(rows):
    out={}
    for mode in ("base","recipe"):
        def data():
            for r in rows:
                p=r["position"]
                for j,x in enumerate(p["x"],1):
                    if p["actions"][j]==p["actions"][0]:
                        continue
                    yield {"position":dict(x=x if mode=="recipe" else x[:8]+x[9:],
                                          rollouts=[[t[0],t[j]] for t in p["rollouts"]])}
        out[mode]=fit(list(data()))
    return out


def measure(rows,m):
    out={}
    for s in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==s]
        values={}
        choice={}
        for k,w in m.items():
            z=[[predict(w,x if k=="recipe" else x[:8]+x[9:])
                if p["actions"][j]!=p["actions"][0] else -1e9 for j,x in enumerate(p["x"],1)] for p in ps]
            values[k]=[max(x) for x in z]
            choice[k]=[(1+max(range(2),key=x.__getitem__)) if max(x)>=MARGIN else 0 for x in z]
            if k=="base":
                base=[1+max(range(2),key=x.__getitem__) for x in z]
        same=set(sorted(range(len(ps)),key=lambda i:(-values["base"][i],i))[:sum(bool(i) for i in choice["recipe"])])
        choice["base_equal"]=[base[i] if i in same else 0 for i in range(len(ps))]
        choice.update(natural=[0]*len(ps),gross=[int(p["actions"][0]!=p["actions"][1]) for p in ps],
                      bottleneck=[2]*len(ps))
        out[str(int(s))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
             disagreement=sum(a!=b for a,b in zip(choice["base_equal"],choice["recipe"],strict=True)),
             edits={k:sum(bool(j) for j in q) for k,q in choice.items()},
             wins={k:sum(t[j][0] for p,j in zip(ps,q,strict=True) for t in p["rollouts"]) for k,q in choice.items()})
    return out


def setup():
    i,h=source_setup()
    return i,{**h,"robot_recipe":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seeds=SEEDS,pins=h,
           files={},coverage={},scope="conditional diagnostic")
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        for f in SEEDS:
            rows=list(pool.map(trace,jobs(f),chunksize=2))
            o["files"][f+"_census"]=core.write_raw(p.with_suffix(f".{f}_census.gz"),rows)
            o["coverage"][f]=summary(rows)
            sel=select(rows,f)
            print(f,o["coverage"][f],len(sel),flush=True)
            if not sel:
                break
            z=list(pool.map(label,((r,TAPES[f]) for r in sel)))
            o["files"][f+"_labels"]=core.write_raw(p.with_suffix(f".{f}_labels.gz"),z)
            if f=="fit":
                m=heads(z)
                path=p.with_suffix(".model.json")
                save(path,m)
                o["files"]["model"]=digest(path)
            o[f]=measure(z,m)
            print(f,o[f],flush=True)
            save(p,o)
    save(p,o)


def audit(p):
    o=json.loads(p.read_bytes())
    i,h=setup()
    assert o["seeds"]==SEEDS and o["pins"]==h
    core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    seen,used=set(),set()
    checks=0
    for f in SEEDS:
        if f not in o["coverage"]:
            assert f=="hold"
            break
        rows=read(f+"_census")
        ks=[tuple(r[k] for k in KEYS) for r in rows]
        assert ks==jobs(f) and not seen.intersection(k[0] for k in ks)
        seen.update(k[0] for k in ks)
        assert summary(rows)==o["coverage"][f]
        sel=select(rows,f)
        if not sel:
            assert f not in o
            for s in (False,True):
                r=max((r for r in rows if r["strict"]==s),key=lambda r:bool(r["position"]))
                assert trace(tuple(r[k] for k in KEYS))==r
                checks+=1
            break
        data=read(f+"_labels")
        for r,z in zip(sel,data,strict=True):
            q=z["position"]
            assert {**z,"position":{k:q[k] for k in r["position"]}}==r
            k=key(r,q)*16
            assert q["tapes"]==list(range(k,k+TAPES[f])) and not used.intersection(q["tapes"])
            used.update(q["tapes"])
            assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==3 and all(
                w in (0,1) and end>=q["turn"] for w,end in t) for t in q["rollouts"])
        for s in (False,True):
            r,z=next((r,z) for r,z in zip(sel,data,strict=True) if r["strict"]==s)
            assert label((r,TAPES[f]))==z
            checks+=1
        if f=="fit":
            m=read("model")
            assert heads(data)==m
        assert measure(data,m)==o[f]
    d=dict(passed=True,exact_replays=checks,boards=len(seen),branches=3*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
