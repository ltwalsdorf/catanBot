"""Rank second settlement swaps that preserve a real first-road expansion route."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from board import EDGES, INCIDENT, settlement_site_open
from planning_snake import board_features
from simulator import Action
from train_first_menu_prevalence_rank import KEYS, core, digest, locked, tapes
from train_graph_proposal_strata import setup
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch

SEED=51447000
BOARDS=84
QUOTA={"fit":14,"hold":12}
TAPES={"fit":6,"hold":8}
MARGIN=.045


def open_paths(buildings,roads,seat,origin):
    """One empty paid edge from the unblocked end of an actual opening road."""
    if roads[origin]!=seat:
        return []
    out=[]
    for at in EDGES[origin]:
        if buildings[at] is not None:
            continue
        for e in INCIDENT[at]:
            if roads[e] is not None:
                continue
            j=next(x for x in EDGES[e] if x!=at)
            if settlement_site_open(buildings,j):
                out.append((j,e))
    return sorted(out)


def profile(v,features,first,origin,site):
    b=list(v.buildings)
    b[site]=(v.seat,1)
    p=tuple(x+y for x,y in zip(features[first][0],features[site][0],strict=True))
    deficit=[max(0,3-x) for x in p]
    routes=[]
    for j,e in open_paths(b,v.roads,v.seat,origin):
        r=features[j][0]
        joint=sum(min(d,x) for d,x in zip(deficit,r,strict=True))
        missing=sum(x>0 and y==0 for x,y in zip(r,p,strict=True))
        routes.append([j,e,joint,missing,sum(r)])
    return dict(production=list(p),routes=routes,
                best=max(([q[2],q[3],q[4]] for q in routes),default=[0,0,0]))


def menu(bot,v,a,step,counts):
    if v.phase!="setup_settlement" or a.kind!="settlement" or a not in v.actions:
        return None
    sites=[j for j,x in enumerate(v.buildings) if x==(v.seat,1)]
    roads=[e for e,x in enumerate(v.roads) if x==v.seat]
    if len(sites)!=1 or len(roads)!=1 or sites[0] not in EDGES[roads[0]]:
        return None
    features=board_features(v.board)
    start=profile(v,features,sites[0],roads[0],a.args[0])
    # A preserved resource route must beat the natural choice at similar production;
    # do not nominate routes merely made better by lowering initial production.
    counts["natural_routes"]=len(start["routes"])
    candidates=[]
    natural_ids={q[0] for q in start["routes"]}
    for z in v.actions:
        if z==a or z.kind!="settlement":
            continue
        counts["alternates"]+=1
        end=profile(v,features,sites[0],roads[0],z.args[0])
        counts["different_route"]+=any(q[0] not in natural_ids for q in end["routes"])
        pp=start["production"]
        qq=end["production"]
        if (sum(qq)<sum(pp)-2 or sum(x>0 for x in qq)<sum(x>0 for x in pp)
           ):
            continue
        counts["production_gate"]+=1
        if end["best"][0]<start["best"][0]+2:
            continue
        counts["frontier_gain_gate"]+=1
        preserved=[q for q in end["routes"] if q[0] not in natural_ids and q[2:]==end["best"]
                   and sum(min(max(3-y,0),x) for y,x in zip(pp,features[q[0]][0],strict=True))>=2]
        if preserved:
            counts["same_resource_basis_gate"]+=1
            candidates.append((end["best"],sum(qq),bot.score(v,z),-z.args[0],z,end,preserved))
    if not candidates:
        return None
    _,_,score,_,z,end,preserved=max(candidates,key=lambda x:x[:4])
    dq=[(y-x)/8 for x,y in zip(start["production"],end["production"],strict=True)]
    dr=[(y-x)/8 for x,y in zip(start["best"],end["best"],strict=True)]
    return dict(step=step,turn=v.turn,origin=roads[0],first=sites[0],
                actions=[core.packed(a),core.packed(z)],profiles=[start,end],targets=preserved,
                x=[(score-bot.score(v,a))/10,*dq,*dr,v.seat/3,
                   (len(end["routes"])-len(start["routes"]))/3])


def census(keys,target=None):
    s=core.source(*keys)
    for i in range(16):
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and v.phase=="setup_settlement" and v.buildings.count((v.seat,1))==1:
            counts=Counter()
            p=menu(b,v,a,i,counts) if not guard and not locked(b) else None
            if target is not None:
                assert p==target
                return s,v,a
            return {**dict(zip(KEYS,keys,strict=True)),"position":p,"funnel":dict(counts)}
        s.advance(a)
    raise ValueError("Missing second settlement")


def jobs(f):
    return [(SEED+2000*(f=="hold")+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def select(rows,fold):
    out=[]
    for s in (False,True):
        q=[r for r in rows if r["strict"]==s and r["position"]]
        seen=set()
        count=Counter()
        for _ in range(QUOTA[fold]):
            choices=[r for r in q if r["seed"] not in seen]
            if not choices:
                return []
            r=min(choices,key=lambda r:(count[r["seat"]],sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest()))
            out.append(r)
            seen.add(r["seed"])
            count[r["seat"]]+=1
    return out


def label(job):
    r,n=job
    p=r["position"]
    s,v,a=census(tuple(r[k] for k in KEYS),p)
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    assert b in v.actions and a!=b
    ts=tapes(r,n)
    return {**r,"tapes":ts,"y":[[branch(s,z,t,r["seat"]) for z in (a,b)] for t in ts]}


def fit(rows):
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([np.mean([b[0]-a[0] for a,b in r["y"]]) for r in rows])
    scale=np.maximum(.15,np.sqrt((x*x).mean(axis=0)))
    u=x/scale
    weights=np.linalg.solve(u.T@u/len(u)+.65*np.eye(u.shape[1]),u.T@y/len(u))
    return dict(scale=scale.tolist(),head=weights.tolist())


def metrics(rows,m):
    out={}
    for s in (False,True):
        rs=[q for q in rows if q["strict"]==s]
        u=np.array([r["position"]["x"] for r in rs])/m["scale"]
        pick=set(np.flatnonzero(u@m["head"]>=MARGIN))
        edit=set(np.argsort([-r["position"]["x"][6] for r in rs],kind="stable")[:len(pick)])
        masks={"natural":set(),"fixed":set(range(len(rs))),"equal_route":edit,"ridge":pick}
        out[str(int(s))]=dict(tapes=sum(len(r["tapes"]) for r in rs),
            wins={k:sum(pair[int(i in q)][0] for i,r in enumerate(rs) for pair in r["y"]) for k,q in masks.items()},
            edits=len(pick),different=len(edit^pick))
    return out


def pin():
    i,h=setup()
    return i,{**h,"proposal":digest(Path(__file__))}


def funnel(rows):
    out={}
    for s in (False,True):
        x=Counter()
        for r in rows:
            if r["strict"]==s:
                x.update(r["funnel"])
        out[str(int(s))]=dict(x)
    return out


def run(p,workers):
    i,h=pin()
    r=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,
           pins=h,files={},folds={},scope="conditional terminal diagnostics")
    def dump(k,values):
        r["files"][k]=core.write_raw(p.with_suffix(f".{k}.gz"),values)
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        for f in ("fit","hold"):
            rows=list(pool.map(census,jobs(f),chunksize=3))
            dump(f+"_census",rows)
            q=select(rows,f)
            c={str(int(s)):len({x["seed"] for x in rows if x["strict"]==s and x["position"]})
               for s in (False,True)}
            r["folds"][f]=dict(boards=c,menus=len(q),funnel=funnel(rows))
            print(f,c,len(q),flush=True)
            save(p,r)
            if not q:
                break
            data=list(pool.map(label,((x,TAPES[f]) for x in q),chunksize=1))
            dump(f+"_labels",data)
            if f=="fit":
                m=fit(data)
                mp=p.with_suffix(".model.json")
                save(mp,m)
                r["files"]["model"]=digest(mp)
            r["folds"][f]["stats"]=metrics(data,m)
            save(p,r)
            print(f,r["folds"][f]["stats"],flush=True)


def audit(p):
    r=json.loads(p.read_bytes())
    i,h=pin()
    assert r["pins"]==h and r["seed"]==SEED
    core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==r["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    seen,used=set(),set()
    checks=0
    for f,g in r["folds"].items():
        rows=read(f+"_census")
        ks=[tuple(x[k] for k in KEYS) for x in rows]
        assert ks==jobs(f) and not seen.intersection(k[0] for k in ks)
        seen.update(k[0] for k in ks)
        q=select(rows,f)
        assert len(q)==g["menus"] and funnel(rows)==g["funnel"]
        if not q:
            for s in (False,True):
                x=max((x for x in rows if x["strict"]==s),key=lambda x:bool(x["position"]))
                assert census(tuple(x[k] for k in KEYS))==x
                checks+=1
            break
        data=read(f+"_labels")
        cells=set()
        for x,y in zip(q,data,strict=True):
            assert {k:y[k] for k in x}==x and y["tapes"]==tapes(x,TAPES[f])
            assert not used.intersection(y["tapes"])
            used.update(y["tapes"])
            assert len(y["y"])==len(y["tapes"]) and all(
                len(z)==2 and all(w in (0,1) and t>=y["position"]["turn"] for w,t in z) for z in y["y"])
            cell=x["strict"],x["seat"]
            if cell not in cells:
                assert label((x,TAPES[f]))==y
                checks+=1
                cells.add(cell)
        if f=="fit":
            m=read("model")
            assert fit(data)==m
        assert metrics(data,m)==g["stats"]
    d=dict(passed=True,replays=checks,branches=2*len(used),report_sha256=digest(p))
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
