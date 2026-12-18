"""Rank initial paid moves with and without a single learned same-turn response."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import train_joint_paid_menus as joint
from train_expert_disagreement import locked, predict
from train_planning_v2 import save
from simulator import Action

c=joint.core
p=joint.common
ARMS=("default","response")
TAPES={"fit":3,"hold":5}
MIN_SUPPORTED=5
JOINT_PATH=Path("experiments/challengers/356/paired.model.json")
JOINT_SHA="29c52a16d6f3539f8effb5b037077b95dd5af76ce76028cd369c7fdb685e283f"
POLICY=None


def init(runtime,champ,graph):
    global POLICY
    p.init(runtime,champ,graph)
    POLICY=(p.read(JOINT_PATH,JOINT_SHA),
            p.read(joint.prev.PRIOR_PATH,joint.prev.PRIOR_SHA)["pooled"])


def action_response(sim,seat,turn):
    if sim.game.winner is not None or sim.game.turn!=turn:
        return None,None
    bot,v=sim.decision()
    b=locked(bot)
    a=bot.choose(v)
    if v.seat!=seat or b or locked(bot):
        return a,a
    estimates=[]
    for direction,pos in c.capture(bot,v,a,{},0).items():
        x=pos["x"]
        k,args=pos["actions"][1]
        if a.kind in c.KINDS[:-1] and k in c.KINDS[:-1]:
            m=POLICY[0]
            value=(joint.vector(x)/m["scale"])@m["joint"]
        elif direction in p.DIRS:
            value=predict(POLICY[1],x)
        else:
            continue
        estimates.append((float(value),Action(k,tuple(args))))
    value,b=max(estimates,key=lambda q:q[0],default=(-1.,a))
    return a,b if value>=joint.MARGIN else a


def exact(r):
    sim=c.source(*(r[k] for k in ("seed","order","seat","strict")))
    q=r["position"]
    for i in range(q["step"]+1):
        bot,v=sim.decision()
        lock=locked(bot)
        a=bot.choose(v)
        if i!=q["step"]:
            sim.advance(a)
    captures=c.capture(bot,v,a,{},i)
    moves=[Action(k,tuple(args)) for k,args in q["actions"]]
    if (lock or locked(bot) or v.seat!=r["seat"] or a!=moves[0]
        or any(m not in v.actions or captures.get(a.kind+">"+m.kind,{}).get("x")!=x
               or captures[a.kind+">"+m.kind]["actions"][1]!=c.packed(m)
               for m,x in zip(moves[1:],q["x"],strict=True))):
        raise ValueError("Exact legal prefix did not replay")
    return sim,moves


def clone_first(sim,move,key=None):
    s=deepcopy(sim,p.memory(sim))
    if key is not None:
        s.game.dice=p.dice(key^0x326D59)
        p.sampled_future(s.game,key^0x326D3A)
    s.game.validate(move)
    s.advance(move)
    return s


def probe(r):
    sim,moves=exact(r)
    turn=sim.game.turn
    flags=[]
    for m in moves:
        s=clone_first(sim,m)
        a,b=action_response(s,r["seat"],turn)
        flags.append(a!=b)
    return {**r,"prefix_probe":flags}


def ready(probes):
    return all(sum(any(r["prefix_probe"]) for r in rows if r["strict"]==strict)>=MIN_SUPPORTED
               for rows in probes.values() for strict in (False,True))


def finish(s,seat,first=None):
    if first is not None:
        s.game.validate(first)
        s.advance(first)
    for _ in range(20000):
        if s.game.winner is not None:
            return [int(s.game.winner==seat),s.game.turn]
        b,v=s.decision()
        s.advance(b.choose(v))
    raise ValueError("Nonterminal continuation")


def labels(job):
    r,n=job
    sim,moves=exact(r)
    turn=sim.game.turn
    keys=joint.prev.keys(r,n)
    tails={k:[] for k in ARMS}
    edited=[]
    for k in keys:
        d,e,flags=[],[],[]
        for first in moves:
            s=clone_first(sim,first,k)
            a,b=action_response(s,r["seat"],turn)
            alter=a!=b
            flags.append(alter)
            if alter:
                # The tape is a generator; rebuild from the identical first move/key.
                mirror=clone_first(sim,first,k)
                if action_response(mirror,r["seat"],turn)!=(a,b):
                    raise ValueError("Same-tape successor did not replay")
                e.append(finish(mirror,r["seat"],b))
            d.append(finish(s,r["seat"],a))
            if not alter:
                e.append(d[-1])
        tails["default"].append(d)
        tails["response"].append(e)
        edited.append(flags)
    q=r["position"]
    return {**r,"position":{**q,"tapes":keys,"tails":tails,"edited":edited}}


def fit(rows):
    return {k:joint.fit([{**r,"position":{**r["position"],"outcomes":r["position"]["tails"][k]}}
                        for r in rows]) for k in ARMS}


def stats(rows,model):
    result={}
    for strict in (False,True):
        wins,edits=Counter(),Counter()
        halves=[Counter(),Counter()]
        for r in rows:
            if r["strict"]!=strict:
                continue
            q=r["position"]
            x=joint.inputs(q)
            a,b=(joint.choose((x/model[k]["scale"])@model[k]["joint"]) for k in ARMS)
            edits.update(default=a!=0,response=b!=0,first_disagree=a!=b)
            for i,(d,e,f) in enumerate(zip(q["tails"]["default"],q["tails"]["response"],q["edited"],strict=True)):
                vals=dict(anchor=d[0][0],default=d[a][0],response=e[b][0],
                          response_without_followthrough=d[b][0],default_with_followthrough=e[a][0])
                wins.update(vals)
                halves[int(i>=TAPES["hold"]//2)].update(vals)
                edits.update(tapes=1,any_second=any(f),used_second=f[b],saved_branches=3-sum(f))
        result["strict" if strict else "ordinary"]=dict(wins=wins,edits=edits,halves=halves)
    return result


def passes(r):
    return all(g["edits"]["first_disagree"]>=3 and g["edits"]["used_second"]>=8
               and g["wins"]["response"]>max(g["wins"][k] for k in ("anchor","default","response_without_followthrough"))
               and all(h["response"]>=h["anchor"] for h in g["halves"]) for g in r.values())


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=37747000)
    a.add_argument("--boards",type=int,default=72)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        raise ValueError("Use complete order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (p.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=p.PIN or sha256(Path(c.__file__).read_bytes()).hexdigest()!=p.FEATURE_SOURCE:
        raise ValueError("Wrong incumbent or feature schema")
    meta=dict(seed=a.seed,boards=a.boards,champion_sha256=p.PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),joint_sha256=JOINT_SHA,
              pooled_sha256=joint.prev.PRIOR_SHA,tapes=TAPES,
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,data):
        return c.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for f,off in (("fit",0),("hold",2000)):
            census[f]=list(pool.map(c.census_job,((a.seed+off+i,i%6,s,b) for i in range(a.boards)
                                                for b in (False,True) for s in range(4))))
            print("census",f,len(census[f]),flush=True)
        support,plan=joint.schedule(census)
        probes={f:list(pool.map(probe,r)) for f,r in plan.items()}
        qualified=bool(probes) and ready(probes)
        counts={f:{str(s):sum(any(r["prefix_probe"]) for r in b if r["strict"]==s) for s in (False,True)}
                for f,b in probes.items()}
        report=dict(meta=meta,support=support,probe_support=counts,census_sha256=raw("census",census),
                    plan_sha256=raw("plan",probes),opened_labels=qualified,diagnostic_pass=False)
        print("successor coverage",counts,qualified,flush=True)
        if qualified:
            def collect(f):
                rows=[]
                for i,r in enumerate(pool.map(labels,((r,TAPES[f]) for r in probes[f])),1):
                    rows.append(r)
                    if i%8==0:
                        print(f,i,flush=True)
                return rows
            fresh=collect("fit")
            model=fit(fresh)
            mp=a.output.with_suffix(".model.json")
            save(mp,model)
            report.update(fit_sha256=raw("fit",fresh),model_sha256=sha256(mp.read_bytes()).hexdigest())
            print("model frozen",report["model_sha256"],flush=True)
            hold=collect("hold")
            scores=stats(hold,model)
            report.update(hold_sha256=raw("hold",hold),hold=scores,diagnostic_pass=passes(scores))
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
