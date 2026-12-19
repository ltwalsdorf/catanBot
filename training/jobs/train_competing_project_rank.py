"""Learn which of two competing point projects actually completes first."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json
from copy import deepcopy

from planning_certified_finish import initial
from planning_economy_beam import access
from simulator import Action,COSTS
from train_coverage_first_rank import source,write_raw
from train_expert_disagreement import locked
from itertools import combinations
import numpy as np
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
from train_project_menu_rank import min_deficit,pay
import train_policy_vote_rank as prior
import train_exact_advisor_rank as sampling

SEED=40747000
TAPES=dict(fit=4,hold=6)
MARGIN=.035


KINDS=prior.core.KINDS
PAID=("road","bank","buy")
RIDGE=.35


HORIZON=8


def targets(bot,v):
    j=v.seat
    cities=[Action("city",(q,)) for q,b in enumerate(v.buildings) if b==(j,1)] if v.buildings.count((j,2))<4 else []
    towns=[Action("settlement",(q,)) for q in access(v.buildings,v.roads,j)]
    if not cities or not towns:
        return None
    return tuple(max(a,key=lambda m:(bot.score(v,m),m.args)) for a in (cities,towns))


def capture(bot,v,a,step):
    j=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind not in (*PAID,"end")
        or not 3<=v.scores[j]<=7 or max(v.scores)>=9 or a not in v.actions
        or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    goal=targets(bot,v)
    if goal is None:
        return None
    legal=[m for m in v.actions if m.kind in (*PAID,"end")]
    if any(bot.score(v,m)>=100 for m in legal):
        return None
    root=initial(v)
    sig=prior.core.signature
    z0=sig(v,a,root)
    def build(m):
        node=root if m.kind=="end" else pay(v,root,m)
        z=sig(v,m,root)
        g=[min_deficit(node.hand,COSTS[q.kind]) for q in goal]
        return z,g
    by={}
    for m in legal:
        z,g=build(m)
        if z[0]!=z0[0]:
            continue
        by[m]=(z,g)
    if len(by)<3 or a not in by:
        return None
    # The projects are selected before branch outcomes. Demand distinct natural
    # resource commitments between equally legal alternatives.
    best=[]
    for i in (0,1):
        key=lambda m:(by[m][1][i],-bot.score(v,m),m.kind,m.args)
        best.append(min(by,key=key))
    if best[0]==best[1] or any(by[best[i]][1][i]>=by[best[1-i]][1][i] for i in (0,1)):
        return None
    if a in best:
        spare=[m for m in by if m not in best]
        best.append(max(spare,key=lambda m:(bot.score(v,m),m.kind,m.args)))
    options=[a,*[m for m in best if m!=a]]
    moves=[]
    for m in options:
        z,g=by[m]
        types=[int(m.kind==k) for k in (*PAID,"end")]
        x=[bot.score(v,m)/10,*z,*(x/4 for x in g),*types,
           *[k*v.scores[j]/10 for k in types],*[k*sum(v.hand)/12 for k in types]]
        moves.append(dict(move=prior.core.packed(m),x=x,gaps=g))
    return dict(step=step,turn=v.turn,actions=moves,targets=[prior.core.packed(q) for q in goal])


def branch(sim,a,key,seat,goals):
    s=deepcopy(sim,memory(sim))
    g=s.game
    start=g.turn
    g.dice=dice(key^0x326D59)
    sampled_future(g,key^0x326D3A)
    g.validate(a)
    s.advance(a)
    first=0
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,first]
        bot,v=s.decision()
        m=bot.choose(v)
        if not first and v.seat==seat and v.turn<=start+HORIZON and m in goals:
            first=goals.index(m)+1
        s.advance(m)
    raise ValueError("Unfinished branch")


def trace(r,target=None):
    s=source(*(r[k] for k in ("seed","order","seat","strict")))
    for step in range(20000):
        if s.game.winner is not None:
            break
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"] and not was and not locked(bot):
            m=capture(bot,v,a,step)
            if m:
                if target is not None and m!=target:
                    raise ValueError("Multi-action fork did not replay")
                return m,s
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Unfinished scan")
    return None,s


def collect(args):
    r=dict(zip(("seed","order","seat","strict"),args,strict=True))
    p,_=trace(r)
    return {**r,"position":p}


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    actions=[Action(k,tuple(x)) for k,x in (m["move"] for m in p["actions"])]
    off=((r["seed"]*8+r["seat"]*2+int(r["strict"]))*20000+p["step"])*16
    keys=list(range(off,off+n))
    goals=[Action(k,tuple(x)) for k,x in p["targets"]]
    return {**r,"position":{**p,"keys":keys,"rollouts":[[branch(s,a,k,r["seat"],goals) for a in actions] for k in keys]}}


def contrast(p,i,j):
    return np.asarray(p["actions"][j]["x"])-np.asarray(p["actions"][i]["x"])


def train(rows):
    regime=Counter(r["strict"] for r in rows)
    xx,yy,ww=[],[],[]
    for r in rows:
        p=r["position"]
        values=np.asarray(p["rollouts"])
        arm=list(combinations(range(len(p["actions"])),2))
        for i,j in arm:
            levels=lambda ix: np.column_stack((values[:,ix,0],values[:,ix,2]==1,values[:,ix,2]==2))
            xx.append(contrast(p,i,j))
            yy.append(np.mean(levels(j)-levels(i),axis=0))
            ww.append(1/(2*regime[r["strict"]]*len(arm)))
    x,y,w=np.asarray(xx),np.asarray(yy),np.asarray(ww)
    scale=np.sqrt(np.maximum((x*x).T@w,.01))
    z=x/scale
    beta=np.linalg.solve(z.T@(w[:,None]*z)+RIDGE*np.eye(z.shape[1]),z.T@(w[:,None]*y))
    return {k:dict(scale=scale.tolist(),weights=coef.tolist())
            for k,coef in (("terminal",beta[:,0]),("project",beta[:,0]+.12*(beta[:,1]+beta[:,2])),
                           ("city",beta[:,1]),("settlement",beta[:,2]))}


def score(p,i,model):
    return float((contrast(p,0,i)/model["scale"])@model["weights"])


def pick(p,model):
    values=[score(p,i,model) for i in range(len(p["actions"]))]
    j=max(range(len(values)),key=lambda i:(values[i],-i))
    return j if values[j]>=MARGIN else 0


def stats(rows,model):
    out={}
    for strict in (False,True):
        wins,edits=Counter(),Counter()
        splits=[Counter(),Counter()]
        counts=Counter()
        losses={k:[] for k in ("terminal","project")}
        realized=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            picks=dict(anchor=0,runner_up=1)
            picks.update({k:pick(p,m) for k,m in model.items() if k in losses})
            edits.update({k:int(j!=0) for k,j in picks.items()})
            edits["different"]+=picks["terminal"]!=picks["project"]
            counts[p["actions"][picks["project"]]["move"][0]]+=1
            for i,y in enumerate(p["rollouts"]):
                x=dict(n=1,**{k:y[j][0] for k,j in picks.items()})
                wins.update(x)
                for k,j in picks.items():
                    realized[k+":"+str(y[j][2])]+=1
                splits[int(i>=len(p["rollouts"])//2)].update(x)
            values=np.asarray(p["rollouts"])[:,:,0].mean(axis=0)
            for k in losses:
                m=model[k]
                loss=[(score(p,j,m)-(values[j]-values[0]))**2 for j in range(1,len(values))]
                losses[k].append(float(np.mean(loss)))
        out[str(int(strict))]=dict(wins=wins,edits=edits,splits=splits,picked=counts,
            menu_mse={k:float(np.mean(v)) for k,v in losses.items()},realized=realized)
    return out


def ready(out):
    return all(g["edits"]["project"]>=6 and g["edits"]["different"]>=4
               and g["wins"]["project"]>max(g["wins"][k] for k in ("anchor","terminal","runner_up"))
               and all(s["project"]>=max(s["anchor"],s["terminal"]) for s in g["splits"]) for g in out.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<2000 or a.boards%6:
        p.error("Use disjoint complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,tapes=TAPES,gate={},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(v).hexdigest() for k,v in dict(champion=champ,graph=graph,
                      job=Path(__file__).read_bytes(),simulator=Path("simulator.py").read_bytes()).items()})
    def raw(k,rows):
        report["hashes"][k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),rows)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for f,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census=list(pool.map(collect,jobs,chunksize=3))
            raw(f+".census",census)
            counts,rows=sampling.schedule(census,f)
            report["gate"][f]=counts
            print(f,counts,flush=True)
            if not rows or (f=="hold" and model is None):
                continue
            labels=list(pool.map(label,((r,TAPES[f]) for r in rows)))
            raw(f,labels)
            if f=="fit":
                model=train(labels)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
                print("frozen",report["model_sha256"],flush=True)
            else:
                report["hold"]=stats(labels,model)
                report["passed"]=ready(report["hold"])
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
