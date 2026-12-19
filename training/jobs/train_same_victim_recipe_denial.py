"""Test late robber placement by recipe denial, holding the stolen-from rival fixed."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import TILES
from planning_economy_beam import access
from simulator import Action,COSTS,covers
from train_competing_project_rank import dice,memory,prior,sampled_future,source,write_raw
from train_expert_disagreement import locked
from train_knight_production_release import receipt
from train_planning_v2 import save

SEED=41547000
TAPES={"fit":5,"hold":8}


def recipes(v,seat):
    r=[]
    if (seat,1) in v.buildings and v.buildings.count((seat,2))<4:
        r.append(COSTS["city"])
    if v.buildings.count((seat,1))<5 and access(v.buildings,v.roads,seat):
        r.append(COSTS["settlement"])
    return r


def hands_after_steal(dist,size):
    rows=sorted(((tuple(h),w) for h,w in dist.items() if sum(h)==size and w>0),
                key=lambda z:(-z[1],z[0]))[:12]
    tot=sum(w for h,w in rows)
    if size<=0 or tot<.35:
        return None
    after=Counter()
    for h,w in rows:
        for r,qty in enumerate(h):
            if qty:
                after[tuple(x-int(i==r) for i,x in enumerate(h))]+=w*qty/size/tot
    return after


def value(v,rival,tile,after,goals):
    view=replace(v,seat=rival)
    rate=ours=finish=0.
    for n in range(2,13):
        if n==7:
            continue
        p=(6-abs(7-n))/36
        paid=receipt(view,n,tile)
        rate+=p*sum(paid)
        ours+=p*sum(receipt(v,n,tile))
        for h,w in after.items():
            cards=tuple(k+d for k,d in zip(h,paid,strict=True))
            finish+=p*w*any(covers(cards,c) for c in goals)
    return (rate,ours,finish)


def capture(bot,v,a,step):
    if v.phase!="robber" or a.kind!="robber" or v.scores[v.seat]>=9:
        return None
    _,rival=a.args
    if rival is None or (rival-v.seat)%4!=1 or v.scores[rival] not in (8,9):
        return None
    options=[m for m in v.actions if m.kind=="robber" and m.args[1]==rival]
    if len(options)<3:
        return None
    goals=recipes(v,rival)
    if not goals:
        return None
    after=hands_after_steal(bot.beliefs(rival),v.hand_sizes[rival])
    if after is None:
        return None
    vals={m:value(v,rival,m.args[0],after,goals) for m in options}
    base=vals[a]
    generic=min(options,key=lambda m:(vals[m][0]-.6*vals[m][1],-bot.score(v,m),m.args))
    # Compare two distinct feasible relocations with zero avoidable new own production harm.
    pool=[m for m in options if m!=generic and vals[m][1]>=base[1]-.10]
    if not pool:
        return None
    narrow=min(pool,key=lambda m:(vals[m][2],-bot.score(v,m),m.args))
    if (generic==a or narrow==a or
            vals[generic][2]-vals[narrow][2]<.012 or base[2]-vals[narrow][2]<.012):
        return None
    return dict(step=step,turn=v.turn,rival=rival,score=v.scores[rival],
                actions=[[m.kind,list(m.args)] for m in (a,generic,narrow)],
                x=[1,v.scores[v.seat]/10,v.scores[rival]/10,v.hand_sizes[rival]/12,
                   *(vals[m][0]-base[0] for m in (generic,narrow)),
                   *(vals[m][1]-base[1] for m in (generic,narrow)),
                   *(vals[m][2]-base[2] for m in (generic,narrow))])


def trace(r,expected=None):
    s=source(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(20000):
        if s.game.winner is not None:
            if expected is None:
                return None,s
            break
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"] and not was and not locked(bot):
            p=capture(bot,v,a,i)
            if p is not None:
                if expected is not None and p!=expected:
                    raise ValueError("Replay mismatch")
                return p,s
        s.advance(a)
    raise ValueError("Unfinished game or missing fork")


def collect(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    p,_=trace(r)
    return {**r,"position":p}


def branch(s,a,key,seat,rival):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(key ^ 0x7B442)
    sampled_future(g,key ^ 0xC198)
    g.validate(a)
    start=g.turn
    sim.advance(a)
    rival_point=False
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),int(g.winner==rival and g.turn==start+1),
                    int(rival_point),g.turn]
        bot,v=sim.decision()
        m=bot.choose(v)
        sim.advance(m)
        if v.seat==rival and v.turn==start+1 and m.kind in ("city","settlement"):
            rival_point=True
    raise ValueError("Unfinished branch")


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    actions=[Action(k,tuple(x)) for k,x in p["actions"]]
    un=((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys=list(range(un,un+n))
    return {**r,"keys":keys,"outcomes":[[branch(s,a,k,r["seat"],p["rival"]) for a in actions] for k in keys]}


def fit(rows):
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([np.mean([[b[0]-a[0],c[0]-a[0]] for a,b,c in r["outcomes"]],axis=0) for r in rows])
    def ridge(z):
        return np.linalg.solve(z.T@z+3*np.eye(z.shape[1]),z.T@y).tolist()
    return dict(generic=ridge(x[:,:8]),exact=ridge(x))


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if strict!=r["strict"]:
                continue
            c["menus"]+=1
            x=r["position"]["x"]
            picks=dict(anchor=0,pips=1,recipe=2)
            for name in ("generic","exact"):
                pred=np.asarray(x[:8] if name=="generic" else x)@model[name]
                j=int(np.argmax(pred))
                picks[name]=j+1 if pred[j]>=.035 else 0
            c["rank_edits"]+=picks["exact"]!=0
            c["different"]+=picks["exact"]!=picks["generic"]
            for tape in r["outcomes"]:
                c["games"]+=1
                for k,j in picks.items():
                    win,close,point,_=tape[j]
                    c[k]+=win
                    c[k+"_rival_close"]+=close
                    c[k+"_rival_point"]+=point
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=120)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<=600 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,coverage={},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    def raw(k,rows):
        report["hashes"][k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),rows)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for s in range(4) for b in (False,True)]
            rows=list(pool.map(collect,jobs,chunksize=4))
            raw(split+".census",rows)
            groups=[[r for r in rows if r["strict"]==b and r["position"]] for b in (False,True)]
            report["coverage"][split]=list(map(len,groups))
            print(split,report["coverage"][split],flush=True)
            if min(map(len,groups))<12 or (split=="hold" and model is None):
                continue
            cap=24 if split=="fit" else 18
            selected=[g[i*len(g)//min(cap,len(g))] for g in groups for i in range(min(cap,len(g)))]
            labeled=list(pool.map(label,((r,TAPES[split]) for r in selected)))
            raw(split,labeled)
            if split=="fit":
                model=fit(labeled)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(labeled,model)
            if split=="hold":
                report["passed"]=all(g["rank_edits"]>=4 and g["different"]>=4 and
                    g["exact"]>max(g[k] for k in ("anchor","pips","recipe","generic"))
                    for g in report[split].values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
