"""Compare two equally funded road-then-settlement packages on actual states."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from planning_certified_finish import certificate
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_mature_card_opportunity as learner
from copy import deepcopy
from dataclasses import replace
from simulator import COSTS,bank_rate,covers
from planning_certified_finish import advance,initial,score,steps
from planning_economy_beam import access
from planning_v2 import production
from board import INCIDENT, TOUCHES

p,c=learner.p,learner.p.core
TAPES={"fit":4,"hold":8}
CAP={"fit":24,"hold":16}
OFFSETS={"fit":0,"hold":2000}
FLOOR=10
PRICE=tuple(x+y for x,y in zip(COSTS["road"],COSTS["settlement"],strict=True))


def branch(sim,plan,key,seat):
    q=p.prior
    s=deepcopy(sim,q.memory(sim))
    g=s.game
    start=g.turn
    g.dice=q.dice(key^0x326D59)
    q.sampled_future(g,key^0x326D3A)
    for a in plan:
        bot,v=s.decision()
        if g.winner is not None or v.turn!=start or v.seat!=seat or a not in v.actions:
            raise ValueError("Nonlegal package step")
        g.validate(a)
        s.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn]
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Nonterminal continuation")


def menu(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="road" or a not in v.actions
        or v.scores[p]>=9 or not covers(v.hand,PRICE)):
        return None
    if sum(m.kind=="road" for m in v.actions)<2 or certificate(v):
        return None
    start=initial(v)
    old=set(access(start.buildings,start.roads,p))
    original=production(v.board,start.buildings,v.robber)[p]
    options={}
    for m in v.actions:
        if m.kind!="road":
            continue
        after=advance(start,p,v.board,m)
        if score(after,p)>=10:
            return None
        rows=[]
        for n in steps(after,p,v.board,bank=False):
            if n.kind!="settlement" or n.args[0] in old:
                continue
            end=advance(after,p,v.board,n)
            if score(end,p)>=10:
                return None
            site=n.args[0]
            prod=production(v.board,end.buildings,v.robber)[p]
            before_after=tuple(y-x for x,y in zip(original,prod,strict=True))
            ports=tuple((bank_rate(v.board.ports,start.buildings,p,r)-
                       bank_rate(v.board.ports,end.buildings,p,r))/4 for r in range(5))
            other=int(any(end.roads[e] not in (None,p) for e in INCIDENT[site]))
            score0=bot.score(v,m)+bot.score(replace(v,buildings=after.buildings,roads=after.roads,hand=after.hand),n)
            rows.append((m,n,sum(before_after),score0,before_after,ports,other,len(access(end.buildings,end.roads,p))))
        if rows:
            options[m]=rows
    if a not in options:
        return None
    z=max(options[a],key=lambda q:(q[3],q[2],q[1].args))
    pool=[q for m,rows in options.items() if m!=a for q in rows if q[1]!=z[1]]
    if not pool:
        return None
    b=max(pool,key=lambda q:(q[2],q[3],q[0].args,q[1].args))
    direction="alternate-yield" if b[2]>z[2]+1e-8 else "anchor-yield" if z[2]>b[2]+1e-8 else "equal-yield"
    base=[v.turn/100,v.scores[p]/10,(b[3]-z[3])/10,z[2],b[2]]
    extra=[*(y-x for x,y in zip(z[4],b[4],strict=True)),*(y-x for x,y in zip(z[5],b[5],strict=True)),
           b[6]-z[6],(b[7]-z[7])/10]
    return dict(step=i,turn=v.turn,key=direction,direction=direction,
                actions=[[c.packed(m) for m in q[:2]] for q in (z,b)],x=base,extra=extra,
                yields=[z[2],b[2]],price=list(PRICE))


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
    if any(n["boards"]<FLOOR for g in counts.values() for n in g.values()):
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
        raise ValueError("Exact road and settlement package replay mismatch")
    plans=[[Action(k,tuple(args)) for k,args in arm] for arm in q["actions"]]
    tapes=p.keys(r,TAPES[f])
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [branch(sim,m,k,r["seat"]) for m in plans] for k in tapes]}}


def metrics(rows,heads):
    compatible=[{**r,"position":{**r["position"],"card":r["position"]["key"]}} for r in rows]
    return learner.metrics(compatible,heads)


def passes(stats):
    return learner.passes(stats)


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=38747000)
    a.add_argument("--boards",type=int,default=114)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        raise ValueError("Require complete order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    meta=dict(price=PRICE,offsets=OFFSETS,seed=a.seed,boards=a.boards,tapes=TAPES,champion_sha256=p.prior.PIN,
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
            head=learner.fit(fresh)
            m=a.output.with_suffix(".model.json")
            save(m,head)
            r.update(fit_sha256=raw("fit",fresh),model_sha256=sha256(m.read_bytes()).hexdigest())
            print("model frozen",r["model_sha256"],flush=True)
            held=collect("hold")
            scores=metrics(held,head)
            r.update(hold_sha256=raw("hold",held),hold=scores,diagnostic_pass=passes(scores))
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
