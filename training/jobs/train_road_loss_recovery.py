"""Train a legal recovery choice immediately after losing Longest Road."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action, longest_road
from train_competing_project_rank import dice, memory, prior, sampled_future, source, write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save

SEED = 41047000
TAPES = {"fit": 5, "hold": 8}
KINDS = ("road","city","settlement","buy","end")


def road_candidate(v, m, length, threshold):
    roads=list(v.roads)
    roads[m.args[0]]=v.seat
    n=longest_road(v.buildings,roads,v.seat)
    return n if n>length and n>=threshold-1 else 0


def capture(bot,v,a,step,lost):
    if (lost is None or not 0<=v.turn-lost<=4 or v.phase!="main" or v.offer is not None
            or v.road_award==v.seat or max(v.scores)>=9 or a.kind not in KINDS):
        return None
    pivots=[m for m in v.actions if m.kind in KINDS[1:]]
    roads=[m for m in v.actions if m.kind=="road"]
    if not pivots or not roads:
        return None
    lengths=[longest_road(v.buildings,v.roads,j) for j in range(4)]
    j=v.seat
    rivalmax=max(lengths[k] for k in range(4) if k!=j)
    threshold=max(5,rivalmax+1)
    pairs=[(road_candidate(v,m,lengths[j],threshold),bot.score(v,m),m.args,m) for m in roads]
    n,rs,_,r=max(pairs)
    if not n:
        return None
    p=max(pivots,key=lambda m:(bot.score(v,m),m.kind,m.args))
    if any(bot.score(v,m)>=100 for m in (a,r,p)):
        return None
    if a==r:
        b=p
    elif a.kind=="road":
        return None
    else:
        b=r
    return dict(step=step,turn=v.turn,lost=lost,original_holder=v.road_award,
                actions=[[m.kind,list(m.args)] for m in (a,b)],lengths=lengths,threshold=threshold,
                x=[1,float(a==r),n-threshold, float(v.road_award is None),
                   (bot.score(v,b)-bot.score(v,a))/10,v.scores[j]/10,
                   max(v.scores[k] for k in range(4) if k!=j)/10,sum(v.hand)/12,
                   *[int(p.kind==k) for k in KINDS[1:]]])


def trace(r,expected=None):
    s=source(*(r[k] for k in ("seed","order","seat","strict")))
    seat=r["seat"]
    losses=0
    lost=None
    for step in range(20000):
        g=s.game
        if g.winner is not None:
            if expected is None:
                return None,s,losses
            break
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not was and not locked(bot):
            p=capture(bot,v,a,step,lost)
            if p is not None:
                if expected is not None and p!=expected:
                    raise ValueError("Fork replay differs")
                return p,s,losses
        before=g.road_award
        s.advance(a)
        if before==seat and g.road_award!=seat:
            losses+=1
            lost=g.turn
    raise ValueError("Unfinished source or missing fork")


def collect(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    p,_,n=trace(r)
    return {**r,"position":p,"losses_before_exit":n}


def branch(s,a,key,seat):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(key ^ 0x172AD)
    sampled_future(g,key ^ 0xB410)
    g.validate(a)
    start=g.turn
    sim.advance(a)
    regained=g.road_award==seat
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),int(regained),int(g.road_award==seat),g.turn]
        bot,v=sim.decision()
        sim.advance(bot.choose(v))
        if g.turn<=start+4 and g.road_award==seat:
            regained=True
    raise ValueError("Unfinished branch")


def label(args):
    r,n=args
    p,s,_=trace(r,r["position"])
    actions=[Action(k,tuple(x)) for k,x in p["actions"]]
    un=((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys=list(range(un,un+n))
    return {**r,"keys":keys,"outcomes":[[branch(s,m,k,r["seat"]) for m in actions] for k in keys]}


def fit(rows):
    x=np.array([r["position"]["x"] for r in rows])
    y=np.array([np.mean([b[0]-a[0] for a,b in r["outcomes"]]) for r in rows])
    return np.linalg.solve(x.T@x+3*np.eye(x.shape[1]),x.T@y).tolist()


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            c["menus"]+=1
            p=r["position"]
            road=int(p["actions"][1][0]=="road")
            pred=int(np.dot(p["x"],model)>=.035)
            choices=dict(anchor=0,reclaim=road,pivot=1-road,rank=pred)
            c["rank_edits"]+=pred
            for pair in r["outcomes"]:
                c["games"]+=1
                for k,j in choices.items():
                    win,near,final,_=pair[j]
                    c[k]+=win
                    c[k+"_regained"]+=near
                    c[k+"_held_final"]+=final
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=108)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<=600 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,coverage={},loss_games={},hashes={},passed=False,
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
            report["loss_games"][split]=[sum(bool(r["losses_before_exit"]) for r in rows if r["strict"]==b)
                                         for b in (False,True)]
            print(split,report["coverage"][split],report["loss_games"][split],flush=True)
            if min(map(len,groups))<12 or (split=="hold" and model is None):
                continue
            cap=28 if split=="fit" else 24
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
                report["passed"]=all(g["rank_edits"]>=4 and
                    g["rank"]>max(g[k] for k in ("anchor","reclaim","pivot"))
                    for g in report[split].values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
