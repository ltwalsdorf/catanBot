"""Compare single-runner-up and all-pairs fit on identical legal move menus."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json

from planning_certified_finish import initial
from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_expert_disagreement import locked
from itertools import combinations
import numpy as np
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_policy_vote_rank as prior
import train_exact_advisor_rank as sampling

SEED=40447000
TAPES=dict(fit=4,hold=6)
MARGIN=.035


KINDS=prior.core.KINDS
PAID=("road","bank","buy")
RIDGE=.35


def capture(bot,v,a,step):
    q=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind not in (*PAID,"end")
        or not 3<=v.scores[q]<=7 or max(v.scores)>=9 or a not in v.actions
        or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    legal=[m for m in v.actions if m.kind in (*PAID,"end")]
    if any(bot.score(v,m)>=100 for m in legal):
        return None
    root=initial(v)
    sig=prior.core.signature
    anchor=sig(v,a,root)
    adds=[]
    for k in (*PAID,"end"):
        if k==a.kind:
            continue
        domain=[m for m in legal if m.kind==k]
        if domain:
            b=max(domain,key=lambda m:(bot.score(v,m),m.args))
            z=sig(v,b,root)
            if z[0]==anchor[0]:
                adds.append((b,z))
    if len({b.kind for b,_ in adds if b.kind in PAID}|({a.kind} if a.kind in PAID else set()))<2 or len(adds)<2:
        return None
    adds.sort(key=lambda z:(-bot.score(v,z[0]),z[0].kind,z[0].args))
    moves=[(a,anchor),*adds]
    peak=max(v.scores[j] for j in range(4) if j!=q)
    rows=[]
    for m,z in moves:
        kind=[int(m.kind==k) for k in (*PAID,"end")]
        x=[bot.score(v,m)/10,*z,*kind,*[k*v.scores[q]/10 for k in kind],
           *[k*peak/10 for k in kind],*[k*sum(v.hand)/12 for k in kind]]
        rows.append(dict(move=prior.core.packed(m),x=x))
    return dict(step=step,turn=v.turn,actions=rows)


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
    return {**r,"position":{**p,"keys":keys,"rollouts":[[branch(s,a,k,r["seat"]) for a in actions] for k in keys]}}


def contrast(p,i,j):
    return np.asarray(p["actions"][j]["x"])-np.asarray(p["actions"][i]["x"])


def pairs(p,which):
    return [(0,1)] if which=="single" else list(combinations(range(len(p["actions"])),2))


def train(rows):
    models={}
    for which in ("single","multi"):
        xx,yy,ww=[],[],[]
        regime=Counter(r["strict"] for r in rows)
        for r in rows:
            p=r["position"]
            arm=pairs(p,which)
            wins=np.asarray(p["rollouts"])[:,:,0]
            for i,j in arm:
                xx.append(contrast(p,i,j))
                yy.append(float(np.mean(wins[:,j]-wins[:,i])))
                ww.append(1/(2*regime[r["strict"]]*len(arm)))
        x=np.asarray(xx)
        y=np.asarray(yy)
        w=np.asarray(ww)
        scale=np.sqrt(np.maximum((x*x).T@w,.01))
        z=x/scale
        weights=np.linalg.solve(z.T@(w[:,None]*z)+RIDGE*np.eye(z.shape[1]),z.T@(w*y))
        models[which]=dict(scale=scale.tolist(),weights=weights.tolist())
    return models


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
        losses={k:[] for k in model}
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            picks=dict(anchor=0,runner_up=1)
            picks.update({k:pick(p,m) for k,m in model.items()})
            edits.update({k:int(j!=0) for k,j in picks.items()})
            edits["different"]+=picks["single"]!=picks["multi"]
            counts[p["actions"][picks["multi"]]["move"][0]]+=1
            for i,y in enumerate(p["rollouts"]):
                x=dict(n=1,**{k:y[j][0] for k,j in picks.items()})
                wins.update(x)
                splits[int(i>=len(p["rollouts"])//2)].update(x)
            values=np.asarray(p["rollouts"])[:,:,0].mean(axis=0)
            for k,m in model.items():
                loss=[(score(p,j,m)-(values[j]-values[0]))**2 for j in range(1,len(values))]
                losses[k].append(float(np.mean(loss)))
        out[str(int(strict))]=dict(wins=wins,edits=edits,splits=splits,picked=counts,
            menu_mse={k:float(np.mean(v)) for k,v in losses.items()})
    return out


def ready(out):
    return all(g["edits"]["multi"]>=6 and g["edits"]["different"]>=4
               and g["wins"]["multi"]>max(g["wins"][k] for k in ("anchor","single","runner_up"))
               and all(s["multi"]>=max(s["anchor"],s["single"]) for s in g["splits"]) for g in out.values())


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
