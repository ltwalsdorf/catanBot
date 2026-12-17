"""Fit a small ranker only where two released planners recommend different paid moves."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from collect_future_world_teacher import sampled_future
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL, PIN
from planning_action_value import context, features, GLOBAL, LOCAL, KINDS
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import save
from train_warm_policy import IDS, compatible, switch
import validate_strong as standard

PAID=KINDS[:-1]
TAPES=6
RIDGE=0.35
MARGIN=.02
NAMES=("turn","own","leader","engine","hand",*("delta:"+x for x in GLOBAL[:8]),
       *("family:"+x for x in PAID),"site_delta","baseline_score_delta")


def candidates(v, a, b):
    return (v.phase=="main" and v.offer is None and v.scores[v.seat]>=3 and max(v.scores)<9
            and a!=b and a.kind in PAID and b.kind in PAID and a in v.actions and b in v.actions)


def locked(b):
    return any(getattr(b,k,()) for k in ("cert_queue","last_certificate","last_winning_quote"))


def vector(bot,v,a,b):
    ctx=context(v)
    def parts(act):
        f=features(bot,v,act,bot.score(v,act),ctx)
        start=len(GLOBAL)+KINDS.index(act.kind)*len(LOCAL)
        return (*f[:8],*(float(act.kind==k) for k in PAID),f[start+9],f[start+15])
    left,right=parts(a),parts(b)
    return [v.turn/100,ctx[2],ctx[3],sum(ctx[0]),sum(v.hand)/12,
            *(r-l for l,r in zip(left,right,strict=True))]


def branch(sim,memo,action,key,seat):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key ^ 0x83157AF91)
    sampled_future(s.game,key ^ 0x6B2A8801F)
    s.advance(action)
    for _ in range(20000):
        if s.game.winner is not None:
            return [int(s.game.winner==seat),s.game.turn]
        b,v=s.decision()
        s.advance(b.choose(v))
    raise RuntimeError("Unfinished terminal rollout")


def collect(job):
    seed,offset,seat,strict,cfg=job
    order=offset%6
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    teacher=core.policy(0,seat,cfg)
    start=(9,17,25,33)[(offset//6+seat)%4]
    result=dict(seed=seed,seat=seat,strict=strict,order=order,start=start,eligible=0,position=None)
    for _ in range(20000):
        if sim.game.winner is not None:
            return result
        bot,v=sim.decision()
        alternative=None
        if (v.seat==seat and v.turn>=start and v.phase=="main" and v.offer is None
            and v.scores[seat]>=3 and max(v.scores)<9 and not locked(bot)
            and sum(a.kind in PAID for a in v.actions)>=2):
            alternative=deepcopy(bot)
            switch(alternative,teacher)
        a=bot.choose(v)
        if alternative is not None and a.kind in PAID and not locked(bot):
            result["eligible"]+=1
            b=alternative.choose(v)
            if candidates(v,a,b) and not locked(alternative) and max(bot.score(v,a),bot.score(v,b))<100:
                # The tested intervention changes one move only. Both branches retain
                # the incumbent's actual observations and decisions thereafter.
                memo={}
                for other in sim.bots:
                    model=getattr(getattr(other,"bot",other),"model",None)
                    if model is not None:
                        memo[id(model)]=model
                x=vector(bot,v,a,b)
                keys=[((seed*4+seat)*1024+v.turn)*16+i for i in range(TAPES)]
                result["position"]=dict(turn=v.turn,actions=[[j.kind,j.args] for j in (a,b)],x=x,
                    tapes=keys,rollouts=[[branch(sim,memo,j,k,seat) for j in (a,b)] for k in keys])
                return result
        sim.advance(a)
    raise RuntimeError("Unfinished source game")


def fit(rows):
    rows=[r["position"] for r in rows if r["position"]]
    if not rows:
        return dict(center=[0.]*len(NAMES),scale=[1.]*len(NAMES),weights=[0.]*(len(NAMES)+1),fit_positions=0)
    x=np.asarray([r["x"] for r in rows]); center=x.mean(axis=0); scale=np.maximum(x.std(axis=0),.10)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    y=np.asarray([np.mean([pair[1][0]-pair[0][0] for pair in r["rollouts"]]) for r in rows])
    reg=np.diag([RIDGE/4]+[RIDGE]*x.shape[1])
    w=np.linalg.solve(z.T@z/len(z)+reg,z.T@y/len(z))
    return dict(center=center.tolist(),scale=scale.tolist(),weights=w.tolist(),fit_positions=len(x))


def predict(model,x):
    z=np.r_[1.,(np.asarray(x)-model["center"])/model["scale"]]
    return float(z@model["weights"])


def outcomes(rows,model):
    group=[r["position"] for r in rows if r["position"]]
    support=Counter("->".join(a[0] for a in p["actions"]) for p in group)
    result=[]
    for low,high in ((0,3),(3,6)):
        incumbent=expert=ranked=edits=0
        for p in group:
            use=predict(model,p["x"])>=MARGIN
            edits+=use
            for pair in p["rollouts"][low:high]:
                incumbent+=pair[0][0]
                expert+=pair[1][0]
                ranked+=pair[int(use)][0]
        result.append(dict(n=len(group)*(high-low),edits=edits,incumbent=incumbent,expert=expert,ranked=ranked,
                           rank_net=ranked-incumbent,expert_net=expert-incumbent))
    return dict(scheduled=len(rows),opportunities=sum(r["eligible"] for r in rows),
                positions=len(group),support=dict(support),halves=result)


def passes(audit):
    # Diagnostic only: keeping the same policy for prospective full-game validation
    # needs replicated positive signal in both regimes, not release eligibility.
    return all(all(h["edits"]>=8 and h["rank_net"]>0 and h["rank_net"]>=h["expert_net"]
                   for h in group["halves"]) for group in audit.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",default=32247000,type=int)
    p.add_argument("--workers",default=7,type=int)
    p.add_argument("--fit-boards",default=30,type=int)
    p.add_argument("--hold-boards",default=18,type=int)
    a=p.parse_args()
    if any(n<=0 or n>=1000 or n%6 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use one or more complete six-board order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    files=[(docs/cat[k]["path"]).read_bytes() for k in IDS]
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    hashes=[sha256(b).hexdigest() for b in files]
    cfg=[json.loads(b) for b in files]
    if hashes[0]!=PIN or not compatible(*cfg):raise ValueError("Incompatible published models")
    meta=dict(seed=a.seed,fit_boards=a.fit_boards,hold_boards=a.hold_boards,tapes=TAPES,head=check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),config_sha256=dict(zip(IDS,hashes)),
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    checkpoint=a.output.with_suffix(".partial.json")
    cached={}
    if checkpoint.exists():
        snap=json.loads(checkpoint.read_text())
        if snap["meta"]!=meta:raise ValueError("Wrong checkpoint")
        cached={(r["seed"],r["seat"],r["strict"]):r for r in snap["rows"]}
    def run(pool,base,n,label):
        jobs=[(base+i,i,s,strict,cfg[1]) for i in range(n) for strict in (False,True) for s in range(4)]
        pending=[j for j in jobs if (j[0],j[2],j[3]) not in cached]
        for i,r in enumerate(pool.map(collect,pending,chunksize=1),1):
            cached[r["seed"],r["seat"],r["strict"]]=r
            if i%24==0 or i==len(pending):
                save(checkpoint,dict(meta=meta,rows=list(cached.values())))
                print(label,i,"of",len(pending),flush=True)
        return [cached[j[0],j[2],j[3]] for j in jobs]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),cfg[0],graph)) as pool:
        dev=run(pool,a.seed,a.fit_boards,"fit")
        model=fit(dev)
        model.update(threshold=MARGIN,ridge=RIDGE,features=NAMES,expert=IDS[1])
        path=a.output.with_suffix(".model.json")
        save(path,model)
        held=run(pool,a.seed+2000,a.hold_boards,"hold")
    assert not {r["seed"] for r in dev}&{r["seed"] for r in held}
    z=a.output.with_suffix(".rollouts.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as g:
        g.write(json.dumps(dict(fit=dev,hold=held),separators=(",",":")).encode())
    by_regime=lambda group:{k:outcomes([r for r in group if r["strict"]==s],model)
                           for k,s in (("ordinary",False),("strict",True))}
    audited=by_regime(held)
    result=dict(meta=meta,fit=by_regime(dev),hold=audited,pass_diagnostic=passes(audited),
                raw_sha256=sha256(z.read_bytes()).hexdigest(),model_sha256=sha256(path.read_bytes()).hexdigest())
    save(a.output,result)
    checkpoint.unlink()
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
