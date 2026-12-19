"""Compare clean versus warm predecessor source trajectories with exact champion tails."""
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
import train_discard_horizon as lineup
import validate_strong as standard
from train_warm_policy import compatible,switch

p,c=learner.p,learner.p.core
TAPES={"fit":4,"diverse":4,"hold":8}
CAP={"fit":24,"diverse":12,"hold":20}
OFFSETS={"fit":0,"diverse":1000,"hold":2000}
PAID=("road","buy","bank")
PRIOR_ID="planning-winning-offer-55"


def init(root,champ,graph,older):
    global OLDER
    OLDER=older
    p.prior.init(root,champ,graph)


def source(seed,order,seat,strict,mix):
    sim=c.source(seed,order,seat,strict)
    prior=lineup.policy(seed*4+seat,seat,OLDER)
    if mix=="diverse":
        switch(sim.bots[seat],prior)
    return sim


def warm(sim,bot,v,seat,mix,restored):
    if restored or mix!="diverse" or v.turn<12 or v.seat!=seat or v.phase!="roll" or v.offer:
        return restored
    if locked(bot):
        return restored
    switch(bot,lineup.policy(0,seat,lineup._INCUMBENT))
    return True

def menu(bot,v,a,i):
    if a.kind not in PAID or not 16<=v.turn<=48:
        return None
    q=c.capture(bot,v,a,{},i)
    candidates=[(d,r) for d,r in q.items() if d.split(">")[1] in PAID]
    if not candidates or certificate(v):
        return None
    d,r=max(candidates,key=lambda z:(z[0] in ("road>buy","buy>road"),z[1]["x"][-1],z[0]))
    return {**r,"direction":d,"key":d,"extra":[]}


def census(args):
    seed,order,seat,strict,mix=args
    s=source(*args)
    rows={}
    restored=mix!="diverse"
    for i in range(20000):
        if s.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,mix=mix,menus=list(rows.values()))
        bot,v=s.decision()
        restored=warm(s,bot,v,seat,mix,restored)
        was=locked(bot)
        a=bot.choose(v)
        if restored and v.seat==seat and not was and not locked(bot):
            q=menu(bot,v,a,i)
            if q is not None:
                rows.setdefault(q["direction"],q)
        s.advance(a)
    raise ValueError("Nonterminal source")


def schedule(census):
    plan,counts={},{}
    for fold,rows in census.items():
        plan[fold],counts[fold]=[],{}
        for strict in (False,True):
            q=[{**{k:r[k] for k in ("seed","seat","order","strict","mix")},"position":m}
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
    sim=source(*(r[k] for k in ("seed","order","seat","strict","mix")))
    restored=r["mix"]!="diverse"
    for i in range(q["step"]+1):
        bot,v=sim.decision()
        restored=warm(sim,bot,v,r["seat"],r["mix"],restored)
        was=locked(bot)
        a=bot.choose(v)
        if i!=q["step"]:
            sim.advance(a)
    if not restored or v.seat!=r["seat"] or was or locked(bot) or menu(bot,v,a,i)!=q:
        raise ValueError("Exact restored action replay mismatch")
    champ=lineup.policy(0,r["seat"],lineup._INCUMBENT)
    if bot.policy!=champ.policy or bot.weights!=champ.weights:
        raise ValueError("Terminal tail is not exact incumbent")
    k,args=q["actions"][1]
    b=Action(k,tuple(args))
    tapes=p.keys(r,TAPES[f])
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [p.prior.branch(sim,m,k,r["seat"]) for m in (a,b)] for k in tapes]}}


def fit(standard_rows,other):
    merged=[r for strict in (False,True)
            for r in [x for x in standard_rows if x["strict"]==strict][:CAP["diverse"]]]+other
    if len(merged)!=len(standard_rows):
        raise ValueError("Compute mismatch")
    return dict(base=learner.fit(standard_rows)["base"],rich=learner.fit(merged)["base"])


def metrics(rows,heads):
    compatible=[{**r,"position":{**r["position"],"card":r["position"]["key"]}} for r in rows]
    return learner.metrics(compatible,heads)


def passes(stats):
    return learner.passes(stats)


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=43747000)
    a.add_argument("--boards",type=int,default=72)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        raise ValueError("Require complete order blocks")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    prior=(docs/cat[PRIOR_ID]["path"]).read_bytes()
    if not compatible(json.loads(champ),json.loads(prior)):
        raise ValueError("Incompatible exact planners")
    meta=dict(prior_sha256=sha256(prior).hexdigest(),prior_id=PRIOR_ID,offsets=OFFSETS,seed=a.seed,boards=a.boards,tapes=TAPES,champion_sha256=p.prior.PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              learner_sha256=sha256(Path(learner.__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,data):
        return c.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph,json.loads(prior))) as pool:
        data={}
        for f,off in OFFSETS.items():
            data[f]=list(pool.map(census,((a.seed+off+i,i%6,s,b,f) for i in range(a.boards)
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
            other=collect("diverse")
            head=fit(fresh,other)
            m=a.output.with_suffix(".model.json")
            save(m,head)
            r.update(fit_sha256=raw("fit",fresh),diverse_sha256=raw("diverse",other),model_sha256=sha256(m.read_bytes()).hexdigest())
            print("model frozen",r["model_sha256"],flush=True)
            held=collect("hold")
            scores=metrics(held,head)
            r.update(hold_sha256=raw("hold",held),hold=scores,diagnostic_pass=passes(scores))
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
