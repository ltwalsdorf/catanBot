"""Test whether same-branch realized project supervision improves terminal ranking."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS
from planning_certified_finish import certificate
from planning_economy_beam import access
from weighted_bot import build_deficit
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_mature_card_opportunity as learner
from copy import deepcopy
import numpy as np
from train_expert_disagreement import RIDGE

p,c=learner.p,learner.p.core
TAPES={"fit":4,"hold":8}
CAP={"fit":32,"hold":24}
OFFSETS={"fit":0,"hold":2000}
PAID=("road","buy","bank")
HORIZON=8
MIN_SEPARATED=6
MIN_FRACTION=.20
AUX_SCALE=.40
RANK=1


def branch(sim,a,key,seat,goal):
    """Run one continuation; auxiliary labels do not affect any move."""
    q=p.prior
    s=deepcopy(sim,q.memory(sim))
    g=s.game
    start=g.turn
    g.dice=q.dice(key^0x326D59)
    q.sampled_future(g,key^0x326D3A)
    g.validate(a)
    s.advance(a)
    built=None
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,built]
        bot,v=s.decision()
        move=bot.choose(v)
        if built is None and v.seat==seat and v.turn<=start+HORIZON and move==goal:
            built=v.turn
        s.advance(move)
    raise ValueError("Nonterminal continuation")


def project(bot,v):
    """Choose one currently accessible point-building site, without looking ahead."""
    j=v.seat
    options=[Action("settlement",(q,)) for q in access(v.buildings,v.roads,j)]
    if v.buildings.count((j,2))<4:
        options.extend(Action("city",(q,)) for q,x in enumerate(v.buildings) if x==(j,1))
    if not options:
        return None
    return min(options,key=lambda m:(build_deficit(v.hand,COSTS[m.kind]),-bot.score(v,m),m.kind,m.args))


def menu(bot,v,a,i):
    if a.kind not in PAID:
        return None
    q=c.capture(bot,v,a,{},i)
    candidates=[(d,r) for d,r in q.items() if d.split(">")[1] in PAID and "bank" in d.split(">")]
    if not candidates or certificate(v):
        return None
    d,r=max(candidates,key=lambda z:(z[0] in ("road>buy","buy>road"),z[1]["x"][-1],z[0]))
    goal=project(bot,v)
    if goal is None:
        return None
    return {**r,"direction":d,"key":d,"extra":[],"goal":c.packed(goal)}


def census(args):
    seed,order,seat,strict=args
    s=c.source(*args)
    rows={}
    for i in range(20000):
        if s.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=list(rows.values()))
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not was and not locked(bot):
            q=menu(bot,v,a,i)
            if q is not None:
                rows.setdefault((q["key"],q["direction"]),q)
        s.advance(a)
    raise ValueError("Nonterminal source")


def schedule(census):
    plan,counts={},{}
    for fold,rows in census.items():
        plan[fold],counts[fold]=[],{}
        for strict in (False,True):
            q=[{**{k:r[k] for k in ("seed","seat","order","strict")},"position":m}
               for r in rows if r["strict"]==strict for m in r["menus"]]
            n=len({r["seed"] for r in q})
            counts[fold][str(strict)]=dict(boards=n,menus=len(q),directions=dict(Counter(r["position"]["direction"] for r in q)))
            q.sort(key=lambda r:sha256(repr(r).encode()).digest())
            boards,seats,orders,directions=Counter(),Counter(),Counter(),Counter()
            for _ in range(min(CAP[fold],n)):
                r=min(q,key=lambda r:(boards[r["seed"]],directions[r["position"]["direction"]],
                                      seats[r["seat"]],orders[r["order"]]))
                q=[a for a in q if a["seed"]!=r["seed"]]
                boards[r["seed"]]+=1
                seats[r["seat"]]+=1
                orders[r["order"]]+=1
                directions[r["position"]["direction"]]+=1
                plan[fold].append(r)
    if any(n["boards"]<CAP[k] for k,g in counts.items() for n in g.values()):
        return counts,{}
    return counts,plan


def label(job):
    f,r=job
    q=r["position"]
    sim=c.source(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(q["step"]+1):
        bot,v=sim.decision()
        was=locked(bot)
        a=bot.choose(v)
        if i!=q["step"]:
            sim.advance(a)
    if v.seat!=r["seat"] or was or locked(bot) or menu(bot,v,a,i)!=q:
        raise ValueError("Exact economic action replay mismatch")
    k,args=q["actions"][1]
    b=Action(k,tuple(args))
    goal=Action(q["goal"][0],tuple(q["goal"][1]))
    tapes=p.keys(r,TAPES[f])
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [branch(sim,m,k,r["seat"],goal) for m in (a,b)] for k in tapes]}}


def target(outcomes):
    def row(t):
        return [t[0],int(t[2] is not None)]
    pair=np.asarray([[row(a),row(b)] for a,b in outcomes])
    return (pair[:,1]-pair[:,0]).mean(axis=0)


def fit_signal(rows):
    out={}
    for strict in (False,True):
        g=Counter(win_discordant=0,distinguished=0,same_sign=0,opposite_sign=0)
        for r in rows:
            if r["strict"]!=strict:
                continue
            for a,b in r["position"]["outcomes"]:
                win=b[0]-a[0]
                aux=int(b[2] is not None)-int(a[2] is not None)
                g["win_discordant"]+=win!=0
                g["distinguished"]+=win!=0 and aux!=0
                g["same_sign"]+=win*aux==1
                g["opposite_sign"]+=win*aux==-1
        out[str(strict)]=g
    return out


def supported(signal):
    return all(g["distinguished"]>=MIN_SEPARATED and g["distinguished"]>=MIN_FRACTION*g["win_discordant"]
               for g in signal.values())


def fit(rows):
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([target(r["position"]["outcomes"]) for r in rows])
    y[:,1:]*=AUX_SCALE
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.10)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    gram=z.T@z/len(x)+np.diag([RIDGE/4]+[RIDGE]*x.shape[1])
    chol=np.linalg.cholesky(gram)
    white=np.linalg.solve(chol,z.T@y/len(x))
    # Project auxiliary tasks and terminal wins into a shared rank-one response subspace.
    _,_,vt=np.linalg.svd(white,full_matrices=False)
    project=vt[:RANK].T@vt[:RANK]
    w=np.linalg.solve(chol.T,white)
    reduced=w@project
    return {k:dict(center=center.tolist(),scale=scale.tolist(),weights=m[:,0].tolist())
            for k,m in (("base",w),("rich",reduced))}


def metrics(rows,heads):
    compatible=[{**r,"position":{**r["position"],"card":r["position"]["key"]}} for r in rows]
    return learner.metrics(compatible,heads)


def passes(stats):
    return learner.passes(stats)


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=38847000)
    a.add_argument("--boards",type=int,default=84)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        raise ValueError("Require complete order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    meta=dict(aux_scale=AUX_SCALE,aux_rank=RANK,horizon=HORIZON,min_separated=MIN_SEPARATED,min_fraction=MIN_FRACTION,offsets=OFFSETS,seed=a.seed,boards=a.boards,tapes=TAPES,champion_sha256=p.prior.PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              learner_sha256=sha256(Path(learner.__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,data):
        return c.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=p.prior.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        data={}
        for f,off in OFFSETS.items():
            data[f]=list(pool.map(census,((a.seed+off+i,i%6,s,b) for i in range(a.boards)
                                           for s in range(4) for b in (False,True))))
            print("census",f,len(data[f]),flush=True)
        coverage,plan=schedule(data)
        r=dict(meta=meta,coverage=coverage,census_sha256=raw("census",data),
               plan_sha256=raw("plan",plan),diagnostic_pass=False)
        print("plan frozen",{k:len(v) for k,v in plan.items()},coverage,flush=True)
        if plan:
            def collect(k):
                out=[]
                for i,row in enumerate(pool.map(label,((k,row) for row in plan[k])),1):
                    out.append(row)
                    if i%8==0:
                        print(k,i,flush=True)
                return out
            fresh=collect("fit")
            signal=fit_signal(fresh)
            r.update(fit_sha256=raw("fit",fresh),fit_signal=signal)
            print("fit coverage",signal,flush=True)
            if supported(signal):
                head=fit(fresh)
                m=a.output.with_suffix(".model.json")
                save(m,head)
                r.update(model_sha256=sha256(m.read_bytes()).hexdigest())
                print("model frozen",r["model_sha256"],flush=True)
                held=collect("hold")
                scores=metrics(held,head)
                r.update(hold_sha256=raw("hold",held),hold=scores,diagnostic_pass=passes(scores))

    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
