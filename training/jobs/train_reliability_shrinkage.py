"""Estimate repeatable move signal, then compare reliability shrinkage to raw learning."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json
import gzip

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
import train_menu_contrast_rank as preceding

SEED=40547000
TAPES=dict(fit=6,hold=8)
MARGIN=.035


KINDS=prior.core.KINDS
PAID=("road","bank","buy")
RIDGE=.35


capture=preceding.capture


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


PINNED=Path("experiments/challengers/385/paired.fit.json.gz")
FIT_SHA="9bf8aa3055496a0d04c81451821e459a94f44ab4e8202487fe26bf6706cf5022"


def historical():
    payload=PINNED.read_bytes()
    if sha256(payload).hexdigest()!=FIT_SHA:
        raise ValueError("Historical fitting-only data mismatch")
    rows=json.loads(gzip.decompress(payload))
    if any(not 40447000<=r["seed"]<40447072 for r in rows):
        raise ValueError("Historical holdout data in training")
    return rows


def contrasts(rows):
    regime=Counter(r["strict"] for r in rows)
    for r in rows:
        p=r["position"]
        options=list(combinations(range(len(p["actions"])),2))
        v=np.asarray(p["rollouts"])[:,:,0]
        for i,j in options:
            yield contrast(p,i,j),v[:,j]-v[:,i],1/(2*regime[r["strict"]]*len(options))


def repeat_variance(diffs,weights):
    halves=[np.split(y,2) for y in diffs]
    a=np.asarray([np.mean(y[0]) for y in halves])
    b=np.asarray([np.mean(y[1]) for y in halves])
    # Independent folds estimate the squared effect around a zero prior.
    return float(np.dot(weights,a*b))


def train(rows):
    x,d,w=zip(*contrasts(rows),strict=True)
    x=np.asarray(x)
    w=np.asarray(w)
    y=np.asarray([np.mean(z) for z in d])
    signal=repeat_variance(d,w)
    global_noise=float(np.dot(w,[np.var(z,ddof=1) for z in d]))
    noise=np.asarray([(np.var(z,ddof=1)*(len(z)-1)+4*global_noise)/(len(z)+3)/len(z) for z in d])
    effect=max(0.,signal)
    shrink=np.divide(effect,effect+noise,out=np.zeros_like(noise),where=(effect+noise)>0)
    scale=np.sqrt(np.maximum((x*x).T@w,.01))
    z=x/scale
    gram=z.T@(w[:,None]*z)+RIDGE*np.eye(z.shape[1])
    models={}
    for which,target in (("raw",y),("shrunk",shrink*y),("neutral",np.zeros_like(y))):
        beta=np.linalg.solve(gram,z.T@(w*target))
        models[which]=dict(scale=scale.tolist(),weights=beta.tolist())
    return dict(heads=models,signal_raw=signal,global_tape_variance=global_noise,
                mean_shrink=float(np.dot(w,shrink)),fit_positions=len(rows))


def score(p,i,model):
    return float((contrast(p,0,i)/model["scale"])@model["weights"])


def pick(p,model):
    values=[score(p,i,model) for i in range(len(p["actions"]))]
    j=max(range(len(values)),key=lambda i:(values[i],-i))
    return j if values[j]>=MARGIN else 0


def stats(rows,parameters):
    model=parameters["heads"]
    out={}
    for strict in (False,True):
        wins,edits=Counter(),Counter()
        splits=[Counter(),Counter()]
        counts=Counter()
        sec=[]
        losses={k:[] for k in model}
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            picks=dict(anchor=0,runner_up=1)
            picks.update({k:pick(p,m) for k,m in model.items()})
            edits.update({k:int(j!=0) for k,j in picks.items()})
            edits["different"]+=picks["raw"]!=picks["shrunk"]
            counts[p["actions"][picks["shrunk"]]["move"][0]]+=1
            for i,y in enumerate(p["rollouts"]):
                x=dict(n=1,**{k:y[j][0] for k,j in picks.items()})
                wins.update(x)
                splits[int(i>=len(p["rollouts"])//2)].update(x)
            a=np.asarray(p["rollouts"])[:,:,0]
            v1,v2=[z.mean(axis=0) for z in np.split(a,2)]
            sec.append(float(np.mean((v1[1:]-v1[0])*(v2[1:]-v2[0]))))
            values=a.mean(axis=0)
            for k,m in model.items():
                loss=[(score(p,j,m)-(values[j]-values[0]))**2 for j in range(1,len(values))]
                losses[k].append(float(np.mean(loss)))
        out[str(int(strict))]=dict(wins=wins,edits=edits,splits=splits,picked=counts,
            menu_mse={k:float(np.mean(v)) for k,v in losses.items()},replicated_effect_second_moment=float(np.mean(sec)))
    return out


def ready(out):
    return all(g["edits"]["shrunk"]>=6 and g["edits"]["different"]>=4
               and g["wins"]["shrunk"]>max(g["wins"][k] for k in ("anchor","raw","runner_up"))
               and g["menu_mse"]["shrunk"]<g["menu_mse"]["neutral"]
               and all(s["shrunk"]>=max(s["anchor"],s["raw"]) for s in g["splits"]) for g in out.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<2000 or a.boards%6 or any(40447000<=k<40449072 for off in (0,2000) for k in range(a.seed+off,a.seed+off+a.boards)):
        p.error("Use disjoint complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,tapes=TAPES,gate={},hashes={},passed=False,historical_fit_sha256=FIT_SHA,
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
                model=train(historical()+labels)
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
