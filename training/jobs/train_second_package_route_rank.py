"""Train on alternative second settlement-road packages and actual draft survival."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from planning_snake import board_features
from simulator import Action
import validate_strong as standard
from train_first_menu_prevalence_rank import KEYS, core, digest, locked, tapes
from train_graph_proposal_strata import setup
from train_planning_v2 import save
from train_recent_pooled_economic_rank import dice, memory, sampled_future
from train_second_site_frontier_rank import open_paths

SEED=51547000
BOARDS=72
QUOTA={"fit":14,"hold":12}
TAPES={"fit":6,"hold":8}
MARGIN=.045


def unpack(m):
    return Action(m[0],tuple(m[1]))


def frontier(b,r,seat,features):
    own=[features[j][0] for j,x in enumerate(b) if x and x[0]==seat]
    p=[sum(x) for x in zip(*own,strict=True)]
    sites={j for e,owner in enumerate(r) if owner==seat for j,_ in open_paths(b,r,seat,e)}
    gap=max((sum(min(max(3-y,0),x) for x,y in zip(features[j][0],p,strict=True))
             for j in sites),default=0)
    return sorted(sites),[len(sites)/6,max((sum(features[j][0]) for j in sites),default=0)/12,gap/6]


def choose_package(sim,seat,first,teacher,site):
    s=deepcopy(sim,memory(sim))
    s.game.validate(site)
    s.advance(site)
    bot,v=s.decision()
    assert v.seat==seat and v.phase=="setup_road"
    road=(bot if teacher is None else teacher).choose(v)
    s.game.validate(road)
    assert road.kind=="road"
    s.advance(road)
    g=s.game
    features=board_features(g.board)
    sites,route=frontier(g.buildings,g.roads,seat,features)
    p=[(x+y)/10 for x,y in zip(features[first][0],features[site.args[0]][0],strict=True)]
    return s,dict(actions=[core.packed(site),core.packed(road)],production=p,sites=sites,route=route)


def trace(k,target=None):
    seed,_,seat,_=k
    sim=core.source(*k)
    for i in range(16):
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==seat and v.phase=="setup_settlement" and v.buildings.count((seat,1))==1:
            assert not guard and not locked(b)
            first=v.buildings.index((seat,1))
            teacher=standard.bot("graph",seed,seat)
            alt=teacher.choose(v)
            assert alt.kind=="settlement" and alt in v.actions
            p=None
            if alt!=a:
                sx,x=choose_package(sim,seat,first,None,a)
                sy,y=choose_package(sim,seat,first,teacher,alt)
                p=dict(step=i,turn=v.turn,packages=[x,y],x=[1,seat/3,(b.score(v,alt)-b.score(v,a))/10,
                  *(n-o for o,n in zip(x["production"],y["production"],strict=True))],
                  route=[*(n-o for o,n in zip(x["route"],y["route"],strict=True)),
                         len(set(y["sites"])-set(x["sites"]))/6,
                         len(set(x["sites"])-set(y["sites"]))/6])
            if target is not None:
                assert p==target
                return sx,sy
            return {**dict(zip(KEYS,k,strict=True)),"position":p}
        sim.advance(a)
    raise ValueError("Second settlement not found")


def jobs(f):
    return [(SEED+2000*(f=="hold")+i,i%6,s,x) for i in range(BOARDS)
            for s in range(4) for x in (False,True)]


def select(rows,f):
    out=[]
    for s in (False,True):
        used=set()
        count=Counter()
        for _ in range(QUOTA[f]):
            q=[r for r in rows if r["strict"]==s and r["position"] and r["seed"] not in used]
            if not q:
                return []
            r=min(q,key=lambda r:(count[r["seat"]],sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest()))
            out.append(r)
            used.add(r["seed"])
            count[r["seat"]]+=1
    return out


def finish_setup(sim,seat):
    for _ in range(16):
        if sim.game.phase=="roll":
            g=sim.game
            return frontier(g.buildings,g.roads,seat,board_features(g.board))
        b,v=sim.decision()
        sim.advance(b.choose(v))
    raise ValueError("Setup did not end")


def terminal(sim,key,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x496D1CE)
    sampled_future(g,key^0x496DEC)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn]
        b,v=s.decision()
        s.advance(b.choose(v))
    raise ValueError("Unfinished terminal continuation")


def label(job):
    r,n=job
    cand=trace(tuple(r[k] for k in KEYS),r["position"])
    final=[finish_setup(s,r["seat"]) for s in cand]
    ts=tapes(r,n)
    return {**r,"final":[[a,b] for a,b in final],"tapes":ts,
            "wins":[[terminal(s,t,r["seat"]) for s in cand] for t in ts]}


def fit(rows):
    y=np.asarray([np.mean([b[0]-a[0] for a,b in r["wins"]]) for r in rows])
    return {k:ridge(rows,y,k) for k in ("basic","route")}


def features(r,k):
    p=r["position"]
    return p["x"]+(p["route"] if k=="route" else [])


def ridge(rows,y,k):
    x=np.asarray([features(r,k) for r in rows])
    scale=np.maximum(.15,np.sqrt((x*x).mean(axis=0)))
    u=x/scale
    m=np.linalg.solve(u.T@u/len(u)+.65*np.eye(u.shape[1]),u.T@y/len(u))
    return dict(scale=scale.tolist(),head=m.tolist())


def stats(rows,m):
    out={}
    for q in (False,True):
        rs=[r for r in rows if r["strict"]==q]
        score={k:(np.asarray([features(r,k) for r in rs])/v["scale"])@v["head"] for k,v in m.items()}
        masks={k:set(np.flatnonzero(v>=MARGIN)) for k,v in score.items()}
        masks["equal_edit"]=set(np.argsort(-score["basic"],kind="stable")[:len(masks["route"])])
        masks.update(natural=set(),fixed=set(range(len(rs))))
        out[str(int(q))]=dict(tapes=sum(len(r["tapes"]) for r in rs),
            routes_now=[sum(len(r["position"]["packages"][i]["sites"]) for r in rs) for i in (0,1)],
            routes_after=[sum(len(r["final"][i][0]) for r in rs) for i in (0,1)],
            surviving=[sum(len(set(r["final"][i][0])&set(r["position"]["packages"][i]["sites"])) for r in rs) for i in (0,1)],
            wins={k:sum(pair[int(j in picks)][0] for j,r in enumerate(rs) for pair in r["wins"]) for k,picks in masks.items()},
            edits={k:len(v) for k,v in masks.items()},different=len(masks["route"]^masks["equal_edit"]))
    return out


def pins():
    i,h=setup()
    return i,{**h,"package_rank":digest(Path(__file__))}


def run(p,workers):
    i,h=pins()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
             seed=SEED,pins=h,files={},folds={},scope="conditional terminal labels")
    def dump(k,rows):
        out["files"][k]=core.write_raw(p.with_suffix(f".{k}.gz"),rows)
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        for f in ("fit","hold"):
            data=list(pool.map(trace,jobs(f),chunksize=2))
            dump(f+"_census",data)
            q=select(data,f)
            cover={str(int(s)):len({r["seed"] for r in data if r["strict"]==s and r["position"]})
                   for s in (False,True)}
            out["folds"][f]=dict(coverage=cover,selected=len(q))
            save(p,out)
            print(f,cover,len(q),flush=True)
            if not q:
                break
            d=list(pool.map(label,((r,TAPES[f]) for r in q),chunksize=1))
            dump(f+"_labels",d)
            if f=="fit":
                m=fit(d)
                f1=p.with_suffix(".model.json")
                save(f1,m)
                out["files"]["model"]=digest(f1)
            out["folds"][f]["stats"]=stats(d,m)
            print(f,out["folds"][f]["stats"],flush=True)
            save(p,out)


def audit(p):
    i,h=pins()
    out=json.loads(p.read_bytes())
    assert out["pins"]==h and out["seed"]==SEED
    core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==out["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    checked=0
    used=set()
    boards=set()
    for f,d in out["folds"].items():
        cs=read(f+"_census")
        ks=[tuple(r[k] for k in KEYS) for r in cs]
        assert ks==jobs(f) and not boards.intersection(q[0] for q in ks)
        boards.update(q[0] for q in ks)
        q=select(cs,f)
        assert len(q)==d["selected"]
        if not q:
            break
        data=read(f+"_labels")
        cells=set()
        for x,r in zip(q,data,strict=True):
            assert {k:r[k] for k in x}==x and r["tapes"]==tapes(x,TAPES[f])
            assert not used.intersection(r["tapes"])
            used.update(r["tapes"])
            assert len(r["wins"])==len(r["tapes"]) and all(
                len(x)==2 and all(w in (0,1) and t>=0 for w,t in x) for x in r["wins"])
            cell=r["strict"],r["seat"]
            if cell not in cells:
                assert label((x,TAPES[f]))==r
                checked+=1
                cells.add(cell)
        if f=="fit":
            m=read("model")
            assert fit(data)==m
        assert stats(data,m)==d["stats"]
    result=dict(passed=True,exact_replays=checked,branches=2*len(used),report_sha256=digest(p))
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
