"""Fit paid city placements using joint four-roll purchase portfolios."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from itertools import combinations_with_replacement
from math import factorial,prod

import numpy as np

from simulator import Action,COSTS
from board import TILES
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=49347000
BOARDS=72
QUOTA={"fit":14,"hold":12}
TAPES={"fit":8,"hold":8}
MARGIN=.04


NUMBERS=range(2,13)
TUPLES=np.asarray(list(combinations_with_replacement(range(11),4)))
PIPS=np.array([6-abs(7-n) for n in NUMBERS])
TAPE_W=np.asarray([factorial(4)/prod(factorial(c) for c in Counter(t).values())
                   for t in TUPLES])*np.prod(PIPS[TUPLES],axis=1)/36**4
KINDS=("city","settlement","buy","road")
PAIR_KEYS=(("city","buy"),("settlement","road"),("city","settlement"),("buy","buy"))


def payouts(v,site):
    demand=np.zeros((11,4,5),dtype=int)
    for tile,number in enumerate(v.board.numbers):
        if tile==v.robber or not number:
            continue
        resource=v.board.resources[tile]
        for q in TILES[tile]:
            b=v.buildings[q]
            if b is not None:
                owner,level=b
                demand[number-2,owner,resource]+=level+int(q==site and owner==v.seat)
    for r in range(5):
        claims=demand[:,:,r]
        over=claims.sum(axis=1)>v.bank[r]
        single=(claims>0).sum(axis=1)==1
        claims[over & ~single]=0
        claims[over & single]=np.minimum(claims[over & single],v.bank[r])
    return demand[:,v.seat,:]


def forecast(v,site):
    g=payouts(v,site)
    cash=np.asarray(v.hand)-COSTS["city"]
    # Four-roll fixed-board approximation. Cap each resource at the
    # current stock across the entire horizon, with no external returns.
    cash=cash+np.minimum(g[TUPLES].sum(axis=1),v.bank)
    buildings=list(v.buildings)
    buildings[site]=(v.seat,2)
    eligible=dict(city=(v.seat,1) in buildings and buildings.count((v.seat,2))<4,
                  settlement=buildings.count((v.seat,1))<5 and bool(core.access(tuple(buildings),v.roads,v.seat)),
                  buy=v.development_remaining>0,road=v.roads.count(v.seat)<15)
    one=np.stack([np.all(cash>=COSTS[k],axis=1)&eligible[k] for k in KINDS],axis=1)
    joint=np.stack([np.all(cash>=np.asarray(COSTS[a])+COSTS[b],axis=1)&eligible[a]&eligible[b]
                    &(a!="buy" or b!="buy" or v.development_remaining>1) for a,b in PAIR_KEYS],axis=1)
    return (list(map(float,TAPE_W@one)),list(map(float,TAPE_W@joint)),
            float(TAPE_W@np.any(joint,axis=1)),float(PIPS@g.sum(axis=1)/36))


def capture(bot,v,a,i):
    if (v.phase!="main" or a.kind!="city" or not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9
        or a not in v.actions or bot.score(v,a)>=100):
        return None
    opts=[b for b in v.actions if b.kind=="city" and b!=a and 0<=bot.score(v,a)-bot.score(v,b)<=7]
    if not opts:
        return None
    fa=forecast(v,a.args[0])
    ranked=[(b,forecast(v,b.args[0])) for b in opts]
    b,fb=max(ranked,key=lambda t:(t[1][2],bot.score(v,t[0]),t[0].args))
    lift=fb[2]-fa[2]
    if lift<.012 or fb[3]<fa[3]-.16:
        return None
    x=[(bot.score(v,b)-bot.score(v,a))/7,v.scores[v.seat]/10,max(v.scores)/10,
       v.turn/100,sum(v.hand)/12,fb[3]-fa[3],*(b-a for a,b in zip(fa[0],fb[0],strict=True))]
    ext=x+[lift,*(b-a for a,b in zip(fa[1],fb[1],strict=True))]
    return dict(step=i,turn=v.turn,actions=[[m.kind,list(m.args)] for m in (a,b)],
                x=x,extended=ext,portfolio=[fa[2],fb[2]])


def census(keys):
    s=core.source(*keys)
    p=None
    for i in range(20000):
        if s.game.winner is not None:
            break
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=capture(bot,v,a,i)
            if p:
                break
        s.advance(a)
    else:
        raise ValueError("Unfinished census")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p} if p else {}}


def structural(g,p):
    return sum(b[1] for b in g.buildings if b and b[0]==p)


def branch(sim,a,key,p):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x625D59)
    sampled_future(g,key^0x625D3A)
    limit=g.turn+12
    initial=structural(g,p)+1
    saved=None
    g.validate(a)
    s.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            built=saved if saved is not None else (1 if structural(g,p)>initial else None)
            return [int(g.winner==p),g.turn,built]
        if saved is None and g.turn>=limit:
            saved=int(structural(g,p)>initial)
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Unfinished rollout")


def labels(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in KEYS))
    for i in range(p["step"]+1):
        bot,v=s.decision()
        before=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or before or locked(bot) or capture(bot,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,tuple(z)) for k,z in p["actions"]]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def fit_heads(data):
    ext=[{"position":dict(r["position"],x=r["position"]["extended"])} for r in data]
    return dict(base=fit(data),portfolio=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["portfolio"],x["extended"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,portfolio=i in use,matched=i in matched)
            c["menus"]+=1
            for k,b in pick.items():
                c[k+"_edits"]+=int(b)
            for j,y in enumerate(x["rollouts"]):
                c["pairs"]+=1
                known=all(z[2] is not None for z in y)
                c["structural_pairs"]+=int(known)
                for k,b in pick.items():
                    c[k]+=y[int(b)][0]
                    if known:
                        c[k+"_built"]+=y[int(b)][2]
                c["portfolio_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["portfolio"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["portfolio_edits"]>=4 and c["portfolio"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["portfolio_first"],c["portfolio_second"])>=0 for c in m.values())


def configure():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.BUCKETS=("economic",)
    fw.QUOTA=QUOTA


def setup():
    init,pins=fw.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    configure()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
             quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for k in ("fit","hold"):
            rows=list(pool.map(census,fw.jobs(k),chunksize=3))
            out["coverage"][k]=fw.coverage(rows)
            out["files"][k+"_census"]=core.write_raw(p.with_suffix(f".{k}-census.json.gz"),rows)
            chosen=fw.select(rows,k)
            print(k,out["coverage"][k],len(chosen),flush=True)
            if not chosen:
                out["decision"]="Insufficient independent menus"
                break
            data=list(pool.map(labels,((r,TAPES[k]) for r in chosen)))
            out["files"][k+"_labels"]=core.write_raw(p.with_suffix(f".{k}-labels.json.gz"),data)
            if k=="fit":
                model=fit_heads(data)
                m=p.with_suffix(".model.json")
                save(m,model)
                out["files"]["model"]=sha256(m.read_bytes()).hexdigest()
            out[k]=metrics(data,model)
            print(k,out[k],flush=True)
            if k=="hold":
                out["gate"]=gate(out[k])
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(p,out)


if __name__=="__main__":
    main()
