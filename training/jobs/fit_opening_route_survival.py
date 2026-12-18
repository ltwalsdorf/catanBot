"""Calibrate public first-road route survival on natural snake drafts."""
from argparse import ArgumentParser
from collections import deque, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

import numpy as np
from board import NEIGHBORS,road_expansion_sites
from simulator import Action
from planning_snake import board_features
from train_planning_v2 import ci,save
import train_opening_road_draft_pressure as source

SEED=39448000
BOARDS=96
B=source.base


def distances(j):
    dist={j:0}
    q=deque([j])
    while q:
        a=q.popleft()
        for b in NEIGHBORS[a]:
            if b not in dist:
                dist[b]=dist[a]+1
                q.append(b)
    return dist


DIST=tuple(distances(i) for i in range(len(NEIGHBORS)))


def short(b,r,j,e):
    return {s:d for s,d in road_expansion_sites(b,r,j,e) if 1<=d<=2}


def observed(args):
    seed,order,j=args
    sim,options=B.opening((seed,order,j,False))
    v=sim.game.view()
    edge=options[0]["edge"]
    targets=short(v.buildings,v.roads,j,edge)
    shadows=source.shadows(v)
    projected=[short(w,v.roads,j,edge) for w in shadows]
    prof=board_features(v.board)
    own=next(i for i,b in enumerate(v.buildings) if b==(j,1))
    occupied=[i for i,b in enumerate(v.buildings) if b and b[0]!=j]
    sim.advance(Action("road",(edge,)))
    for _ in range(18):
        bot,w=sim.decision()
        a=bot.choose(w)
        if w.seat==j and w.phase=="setup_settlement":
            break
        sim.advance(a)
    else:
        raise ValueError("Second settlement not reached")
    blocked_by_buildings=short(w.buildings,v.roads,j,edge)
    roads=list(w.roads)
    roads[edge]=None  # Keep the first edge available as the origin of this query.
    blocked_by_roads=short(w.buildings,tuple(roads),j,edge)
    sim.advance(a)
    after_own=short(tuple(sim.game.buildings),v.roads,j,edge)
    rows=[]
    for s,d in sorted(targets.items()):
        port=int(bool(set(prof[s][2])-set(prof[own][2])))
        proxy=mean(int(s not in q) for q in projected)
        rows.append(dict(site=s,distance=d,port=port,
                     x=[1,(3-j)/3,d/2,sum(prof[s][0])/15,port,
                        min((DIST[s][i] for i in occupied),default=6)/6,proxy],
                     rival=int(s not in blocked_by_buildings),roads=int(s not in blocked_by_roads),
                     own_only=int(s in blocked_by_buildings and s not in after_own),
                     actual_second=a.args[0]))
    return dict(seed=seed,order=order,seat=j,edge=edge,targets=rows)


def examples(rows):
    return [(r["seed"],r["seat"],z) for r in rows for z in r["targets"] if r["seat"]!=3]


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-24,24)))


def fit(rows,n):
    ex=examples(rows)
    x=np.asarray([z["x"][:n] for _,_,z in ex])
    y=np.asarray([z["rival"] for _,_,z in ex])
    penalty=np.diag([.25]+[2.]*(n-1))
    w=np.zeros(n)
    for _ in range(24):
        p=sigmoid(x@w)
        step=np.linalg.solve((x.T*(p*(1-p)))@x+penalty,x.T@(y-p)-penalty@w)
        w+=step
        if np.linalg.norm(step)<1e-9:
            break
    return w.tolist()


def evaluate(rows,models):
    ex=examples(rows)
    out={}
    for name,mask in (("all",lambda z:True),("ports",lambda z:z["port"]),
                      *((f"seat{s}",lambda z,s=s:z["seat"]==s) for s in range(3))):
        chosen=[(b,{**z,"seat":s}) for b,s,z in ex if mask({**z,"seat":s})]
        n=len(chosen)
        if not n:
            out[name]=dict(n=0)
            continue
        summaries=defaultdict(list)
        bd=defaultdict(list)
        for b,z in chosen:
            y=z["rival"]
            preds=[float(sigmoid(np.dot(z["x"][:len(m)],m))) for m in models.values()]
            e=[(y-p)**2 for p in preds]
            for k,val in zip(models,e,strict=True):
                summaries[k].append(val)
            bd[b].append(e[1]-e[2])
        out[name]=dict(n=n,boards=len(bd),rival_losses=sum(z["rival"] for _,z in chosen),
                       own_only=sum(z["own_only"] for _,z in chosen),
                       roads_only=sum(z["roads"] and not z["rival"] for _,z in chosen),
                       brier={k:mean(vals) for k,vals in summaries.items()},
                       shadow_brier_gain_ci95=ci([mean(vals) for vals in bd.values()]))
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (B.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=B.PIN:
        raise ValueError("Incorrect incumbent")
    hashes,results={},{}
    with ProcessPoolExecutor(a.workers,initializer=B.init,initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        for f,o in (("fit",0),("hold",2000)):
            rows=list(pool.map(observed,((SEED+o+i,i%6,s) for i in range(BOARDS) for s in range(4)),chunksize=4))
            hashes[f]=B.write_raw(a.output.with_suffix(f".{f}.json.gz"),rows)
            if f=="fit":
                model={k:fit(rows,n) for k,n in (("geometry",5),("proximity",6),("shadow",7))}
                save(a.output.with_suffix(".model.json"),model)
            results[f]=evaluate(rows,model)
            print(f,results[f],flush=True)
    m=results["hold"]["ports"]
    support=m.get("rival_losses",0)>=20 and m["shadow_brier_gain_ci95"][0]>0
    save(a.output,dict(seed=SEED,boards=BOARDS,hashes=hashes,results=results,port_prediction_gate=support,
                       base=check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print("port prediction gate:",support,flush=True)


if __name__=="__main__":
    main()
