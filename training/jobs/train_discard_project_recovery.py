"""Test one versus two turns of exact project recovery after a real discard."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from planning_certified_finish import initial
from planning_economy_beam import access
from simulator import Action,COSTS
from train_competing_project_rank import dice,memory,prior,sampled_future,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import min_deficit,pay

SEED=41147000
TAPES={"fit":5,"hold":8}
KINDS=("road","bank","buy","end")


def gap(v,a,goal):
    root=initial(v)
    node=root if a.kind=="end" else pay(v,root,a)
    return min_deficit(node.hand,COSTS[goal.kind])


def legal_goal(v,goal):
    if goal.kind=="city":
        return v.buildings[goal.args[0]]==(v.seat,1) and v.buildings.count((v.seat,2))<4
    return goal.args[0] in access(v.buildings,v.roads,v.seat) and v.buildings.count((v.seat,1))<5


def safer(bot,v,a,goal):
    if max(v.scores)>=9 or v.phase!="main" or v.offer is not None or a.kind not in KINDS:
        return None
    if any(m.kind in ("city","settlement") for m in v.actions) or not legal_goal(v,goal):
        return None
    g=gap(v,a,goal)
    options=[(gap(v,m,goal),-bot.score(v,m),m.kind,m.args,m) for m in v.actions if m.kind in KINDS]
    s,neg,_,_,b=min(options)
    if s>=g or max(bot.score(v,a),-neg)>=100:
        return None
    return b,g,s


def capture(bot,v,a,step,discard):
    if discard is None or not 0<=v.turn-discard[0]<=4 or not 3<=v.scores[v.seat]<=7:
        return None
    if v.phase!="main" or v.offer is not None or a.kind not in KINDS:
        return None
    j=v.seat
    pool=[Action("city",(q,)) for q,b in enumerate(v.buildings) if b==(j,1)]
    pool.extend(Action("settlement",(q,)) for q in access(v.buildings,v.roads,j))
    pool=[m for m in pool if legal_goal(v,m)]
    if not pool:
        return None
    goal=min(pool,key=lambda m:(min_deficit(v.hand,COSTS[m.kind]),-bot.score(v,m),m.kind,m.args))
    near=min_deficit(v.hand,COSTS[goal.kind])
    if not 1<=near<=3:
        return None
    z=safer(bot,v,a,goal)
    if z is None:
        return None
    b,old,new=z
    return dict(step=step,turn=v.turn,discard=list(discard),goal=[goal.kind,list(goal.args)],
                actions=[[m.kind,list(m.args)] for m in (a,b)],
                x=[1,discard[1]/5,(v.turn-discard[0])/4,v.scores[j]/10,
                   max(v.scores)/10,near/4,(old-new)/4,float(goal.kind=="city"),
                   (bot.score(v,b)-bot.score(v,a))/10,*[int(a.kind==k) for k in KINDS]])


def trace(r,expected=None):
    s=source(*(r[k] for k in ("seed","order","seat","strict")))
    seat=r["seat"]
    lost=None
    count=0
    for step in range(20000):
        g=s.game
        if g.winner is not None:
            if expected is None:
                return None,s,count
            break
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==seat:
            if not was and not locked(bot):
                p=capture(bot,v,a,step,lost)
                if p is not None:
                    if expected is not None and p!=expected:
                        raise ValueError("Fork replay differs")
                    return p,s,count
            if a.kind=="discard":
                count+=1
                lost=(v.turn,sum(a.args))
        s.advance(a)
    raise ValueError("Unfinished source or missing fork")


def collect(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    p,_,n=trace(r)
    return {**r,"position":p,"discard_count":n}


def branch(s,act,key,seat,goal,persist):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(key ^ 0x6D8A1)
    sampled_future(g,key ^ 0x4ED81)
    g.validate(act)
    start=g.turn
    sim.advance(act)
    edited=completed=False
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),int(completed),int(edited),g.turn]
        bot,v=sim.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and v.turn<=start+4:
            completed=completed or a==goal
            if (persist and not edited and not completed and v.turn==start+4
                    and not was and not locked(bot)):
                new=safer(bot,v,a,goal)
                if new:
                    a=new[0]
                    edited=True
                    g.validate(a)
        sim.advance(a)
    raise ValueError("Unfinished branch")


def label(args):
    r,n=args
    p,s,_=trace(r,r["position"])
    a,b=[Action(k,tuple(x)) for k,x in p["actions"]]
    goal=Action(p["goal"][0],tuple(p["goal"][1]))
    un=((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys=list(range(un,un+n))
    return {**r,"keys":keys,"outcomes":[[branch(s,m,k,r["seat"],goal,q) for m,q in
                                        ((a,False),(b,False),(b,True))] for k in keys]}


def fit(rows):
    x=np.array([r["position"]["x"] for r in rows])
    y=np.array([np.mean([[b[0]-a[0],c[0]-a[0]] for a,b,c in r["outcomes"]],axis=0) for r in rows])
    return np.linalg.solve(x.T@x+3*np.eye(x.shape[1]),x.T@y).tolist()


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            c["menus"]+=1
            pred=np.asarray(r["position"]["x"])@model
            ix=int(np.argmax(pred))
            rank=ix+1 if pred[ix]>=.035 else 0
            c["rank_edits"]+=bool(rank)
            for triple in r["outcomes"]:
                c["games"]+=1
                for k,i in dict(anchor=0,single=1,persist=2,rank=rank).items():
                    win,built,edit,_=triple[i]
                    c[k]+=win
                    c[k+"_built"]+=built
                    c[k+"_next_edit"]+=edit
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<=600 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,coverage={},discard_games={},hashes={},passed=False,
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
            report["discard_games"][split]=[sum(bool(r["discard_count"]) for r in rows if r["strict"]==b)
                                         for b in (False,True)]
            print(split,report["coverage"][split],report["discard_games"][split],flush=True)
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
                report["passed"]=all(g["rank_edits"]>=4 and g["persist_next_edit"]>=12 and
                    g["rank"]>max(g[k] for k in ("anchor","single","persist"))
                    for g in report[split].values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
