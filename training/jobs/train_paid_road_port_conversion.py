"""Compare equally costly paid roads by natural port conversion and terminal wins."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

import numpy as np
from collect_public_afterstate_menus import stable
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import certificate
from planning_economy_beam import access
from planning_v2 import production
from simulator import Action,COSTS,bank_rate,longest_road
from train_coverage_first_rank import source,write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import dice,sampled_future,locked
from train_planning_v2 import save

SEED=39747000
BOARDS=72
FLOOR=12
CAP=24
TAPES={"fit":3,"hold":5}


def identifies(ports,buildings,seat,site):
    b=list(buildings)
    b[site]=(seat,1)
    return [bank_rate(ports,buildings,seat,i)-bank_rate(ports,b,seat,i) for i in range(5)]


def record(bot,v,m,old):
    j=v.seat
    r=list(v.roads)
    r[m.args[0]]=j
    r=tuple(r)
    if longest_road(v.buildings,r,j) >= 5:
        return []
    supply=production(v.board,v.buildings,v.robber)[j]
    rows=[]
    for q in sorted(set(access(v.buildings,r,j))-old):
        b=list(v.buildings)
        b[q]=(j,1)
        prod=production(v.board,tuple(b),v.robber)[j]
        rates=identifies(v.board.ports,v.buildings,j,q)
        rows.append(dict(edge=m.args[0],site=q,rate=rates,
                         pips=round(36*(sum(prod)-sum(supply)),6),
                         utility=sum(s*u for s,u in zip(supply,rates,strict=True)),
                         score=bot.score(v,m)))
    return rows


def menu(bot,v,a,i):
    j=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="road" or a not in v.actions
        or max(v.scores)>=9 or not 3<=v.scores[j]<=7 or v.buildings.count((j,1))>=5
        or any(q.kind in ("city","settlement") for q in v.actions)):
        return None
    hand=[h-r for h,r in zip(v.hand,COSTS["road"],strict=True)]
    deficit=sum(max(0,x-h) for x,h in zip(COSTS["settlement"],hand,strict=True))
    if deficit>2:
        return None
    old=set(access(v.buildings,v.roads,j))
    anchor=record(bot,v,a,old)
    if not anchor:
        return None
    z=max(anchor,key=lambda q:(q["pips"],q["site"]))
    others=[q for b in v.actions if b.kind=="road" and b!=a
            for q in record(bot,v,b,old) if q["site"]!=z["site"] and abs(q["pips"]-z["pips"])<=2
            and bool(sum(q["rate"]))!=bool(sum(z["rate"]))]
    if not others or certificate(v):
        return None
    b=max(others,key=lambda q:(q["pips"],q["score"],q["site"]))
    return dict(step=i,turn=v.turn,deficit=deficit,arms=[z,b],
                direction="toward-port" if any(b["rate"]) else "away-port",
                x=[deficit/2,v.turn/80,(b["pips"]-z["pips"])/2,(b["score"]-z["score"])/10],
                extra=[b["utility"]-z["utility"],(sum(b["rate"])-sum(z["rate"]))/5])


def scan(args,step=None):
    seed,order,seat,strict=args
    sim=source(*args)
    rows={}
    for i in range(20000):
        if sim.game.winner is not None:
            if step is not None:
                raise ValueError("Menu not reached")
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=list(rows.values()))
        bot,v=sim.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and (step is None or i==step) and not was and not locked(bot):
            q=menu(bot,v,a,i)
            if q:
                if step is not None:
                    return sim,q
                rows.setdefault(q["direction"],q)
                if len(rows)==2:
                    return dict(seed=seed,order=order,seat=seat,strict=strict,menus=list(rows.values()))
        sim.advance(a)
    raise ValueError("Unfinished source")


def realized_saving(g,seat,site,resource):
    if not g.buildings[site] or g.buildings[site][0]!=seat:
        return 0
    removed=list(g.buildings)
    removed[site]=None
    return bank_rate(g.board.ports,removed,seat,resource)-g.rate(seat,resource)


def branch(sim,q,key,j):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key ^ 0x976EB4)
    sampled_future(g,key ^ 0x882A12)
    start=g.turn
    a=Action("road",(q["edge"],))
    g.validate(a)
    s.advance(a)
    site=q["site"]
    built=False
    savings=0
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==j),int(built),savings,g.turn]
        b,v=s.decision()
        m=b.choose(v)
        if v.seat==j:
            if g.turn<=start+16 and m==Action("settlement",(site,)):
                built=True
            if built and g.turn<=start+40 and m.kind=="bank":
                savings+=realized_saving(g,j,site,m.args[0])
        s.advance(m)
    raise ValueError("Unfinished branch")


def select(rows):
    out=[]
    support={}
    for strict in (False,True):
        pool=[(r,m) for r in rows if r["strict"]==strict for m in r["menus"]]
        support[str(strict).lower()]=dict(menus=len(pool),boards=len({r["seed"] for r,_ in pool}),
                                          directions=Counter(m["direction"] for _,m in pool))
        seen=set()
        directions,seats,orders=Counter(),Counter(),Counter()
        while pool and len(seen)<CAP:
            r,m=min(pool,key=lambda z:(z[0]["seed"] in seen,directions[z[1]["direction"]]+
                    seats[z[0]["seat"]]+orders[z[0]["order"]],stable("port-conversion",z[0]["seed"],z[0]["seat"],z[1]["step"])))
            if r["seed"] in seen:
                break
            seen.add(r["seed"])
            directions[m["direction"]]+=1;seats[r["seat"]]+=1;orders[r["order"]]+=1
            out.append({k:r[k] for k in ("seed","order","seat","strict")} | {"menu":m})
    return out,support


def replay(task):
    r,n=task
    args=tuple(r[k] for k in ("seed","order","seat","strict"))
    s,m=scan(args,r["menu"]["step"])
    if m!=r["menu"]:
        raise ValueError("Census menu not reproduced")
    keys=[int(stable("port-conversion-tape",*args,i)[:15],16) for i in range(n)]
    return {**r,"keys":keys,"y":[[branch(s,q,k,r["seat"]) for q in m["arms"]] for k in keys]}


def vector(r,full):
    q=r["menu"]
    return [1,*q["x"],*(q["extra"] if full else [])]


def fit(rows):
    y=np.asarray([mean(b[0]-a[0] for a,b in r["y"]) for r in rows])
    return {k:learn(np.asarray([vector(r,v) for r in rows]),y) for k,v in (("geometry",False),("maritime",True))}


def learn(x,y):
    return np.linalg.solve(x.T@x+5*np.eye(x.shape[1]),x.T@y).tolist()


def summary(rows,model):
    out={}
    for strict in (False,True):
        stats=Counter()
        for r in (r for r in rows if r["strict"]==strict):
            picks=[0,1,*[int(np.dot(vector(r,k=="maritime"),w)>.04) for k,w in model.items()]]
            for k,j in zip(("incumbent","alternate","geometry","maritime"),picks,strict=True):
                stats.update({k+"_edits":j,k+"_wins":sum(t[j][0] for t in r["y"])})
            for q,j in (("anchor",0),("alternate",1)):
                stats.update({q+"_target":sum(t[j][1] for t in r["y"]),q+"_saved":sum(t[j][2] for t in r["y"])})
            stats["n"]+=len(r["y"])
        out[str(strict).lower()]=stats
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    d=Path("docs"); cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Incorrect incumbent")
    hashes,support,plan={}, {}, {}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        for f,o in (("fit",0),("hold",2000)):
            rows=list(pool.map(scan,((SEED+o+i,i%6,s,t) for i in range(BOARDS) for s in range(4) for t in (False,True)),chunksize=2))
            hashes[f+"_census"]=write_raw(a.output.with_suffix(f".{f}.census.json.gz"),rows)
            plan[f],support[f]=select(rows)
            print(f,support[f],flush=True)
        result={}
        if all(p["boards"]>=FLOOR for x in support.values() for p in x.values()):
            for f in ("fit","hold"):
                rows=list(pool.map(replay,((r,TAPES[f]) for r in plan[f]),chunksize=1))
                hashes[f]=write_raw(a.output.with_suffix(f".{f}.json.gz"),rows)
                if f=="fit":
                    model=fit(rows)
                    save(a.output.with_suffix(".model.json"),model)
                result[f]=summary(rows,model)
                print(f,result[f],flush=True)
    save(a.output,dict(seed=SEED,boards=BOARDS,hashes=hashes,support=support,floor=FLOOR,results=result,
                       base=check_output(["git","rev-parse","HEAD"],text=True).strip()))
if __name__=="__main__":
    main()
