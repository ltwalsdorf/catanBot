"""Fit refusal likelihood, then evaluate public trackers on never-fit boards."""
from math import log
from collections import Counter
from functools import partial
import numpy as np
from planning_rejection_belief import RejectionTracker,features
from resource_tracker import ResourceTracker
from run import Simulation
from simulator import covers
from train_discard_horizon import seats_for
import train_discard_horizon as runner
import validate_strong as standard

STRENGTHS=(.35,.70,1.)

def source(job,weights=None):
    seed,order,focal,strict=job
    sim=Simulation(seed,seats_for(runner._INCUMBENT,seed,focal,standard.ORDERS[order],strict),
                   resource_observers=True)
    game=sim.game
    trackers=[ResourceTracker(focal),*(RejectionTracker(focal,z,weights) for z in STRENGTHS)] if weights else []
    raw=[]; sampled=Counter()
    for _ in range(20000):
        if game.winner is not None:
            out={"samples":len(raw),"responses":dict(sampled)}
            if trackers:
                out["shift"]=[[x.rejections,x.informative_rejections,x.shift_mass] for x in trackers[1:]]
            return [seed,focal,strict,out,raw]
        bot,v=sim.decision()
        a=bot.choose(v)
        if v.offer is not None and v.offer.maker!=v.seat and a.kind in ("accept","counter","reject") and v.seat!=focal:
            q=v.offer
            y=covers(v.hand,q.take)
            sampled[a.kind]+=1
            if not trackers:
                raw.append([list(features(v.hand,q.give,q.take)),int(a.kind=="reject")])
            else:
                probs=[t.afford_probability(v.seat,q.take) for t in trackers]
                # Tests all future offers on the held trace; this offer's answer
                # has not been observed yet. Truth never enters the tracker.
                raw.append([int(y),*[round(p,8) for p in probs]])
        start=len(game.events)
        sim.advance(a)
        if trackers:
            obs=next(game.resource_views(start,(focal,)))
            for tracker in trackers:tracker.update(obs)
    raise RuntimeError("Unfinished calibration game")

def train(rows):
    x,y=map(np.asarray,zip(*(z for r in rows for z in r[4])))
    # Fixed Newton-ridge logistic fit. Shrink interactions to avoid a strong
    # posterior collapse on unusual multi-card quotes.
    w=np.zeros(x.shape[1])
    prior=np.diag([1.,24.,24.,24.,24.,24.,24.,24.,24.])
    for _ in range(24):
        logits=np.clip(x@w,-24,24)
        p=1/(1+np.exp(-logits))
        H=x.T@(x*(p*(1-p))[:,None])+prior
        step=np.linalg.solve(H,x.T@(p-y)+prior@w)
        w-=step
        if np.max(np.abs(step))<1e-7:break
    return tuple(float(round(z,8)) for z in w)

def summarize(rows):
    t=[x for r in rows for x in r[4]]
    ans={}
    for i,s in enumerate((0.,*STRENGTHS),1):
        affected=[x for x in t if any(abs(z-x[1])>1e-7 for z in x[2:])]
        def score(records):
            if not records:return None
            return {"n":len(records),"brier":sum((x[i]-x[0])**2 for x in records)/len(records),
                    "logloss":-sum(log(min(.9995,max(.0005,x[i] if x[0] else 1-x[i])))
                                   for x in records)/len(records)}
        ans[str(s)]={"all":score(t),"affected":score(affected)}
    return ans

def fit(pool,report,save,output,schedule):
    def panel(name,count,weights=None):
        key=name+"_calibration_raw"
        if key in report:return report[key]
        seed,_=schedule[name]
        jobs=[(seed+i,i%6,focal,bool((i//6)%2)) for i in range(count) for focal in range(4)]
        pkey=key+"_partial"
        raw=report.pop(pkey,[]);seen={(r[0],r[1]) for r in raw}
        for j,r in enumerate(pool.map(partial(source,weights=weights),
                (a for a in jobs if (a[0],a[2]) not in seen),chunksize=2),1):
            raw.append(r)
            if j%96==0:
                save(output,{**report,pkey:raw})
                print(name,len(raw),"of",len(jobs),flush=True)
        raw.sort(key=lambda r:(r[0],r[1]))
        report[key]=raw;save(output,report)
        return raw
    fit_rows=panel("learn",schedule["learn"][1])
    w=train(fit_rows)
    held=panel("held",schedule["held"][1],w)
    modes={"all":summarize(held),
           "mixed":summarize([r for r in held if not r[2]]),
           "strict":summarize([r for r in held if r[2]])}
    base=modes["all"]["0.0"]["affected"]
    ranking={}
    for k in STRENGTHS:
        name=str(k);q=modes["all"][name]["affected"]
        d=[(m[name]["affected"]["brier"]-m["0.0"]["affected"]["brier"])
           for m in modes.values() if m[name]["affected"]]
        ranking[name]={"eligible":bool(q and q["n"]>=150 and q["brier"]<=base["brier"]-.001
                                       and q["logloss"]<base["logloss"] and max(d)<=.001),
                       "delta_brier":q["brier"]-base["brier"] if q else 0.}
    report["calibration"]={"learn_games":len(fit_rows),"held_games":len(held),
          "learn_responses":sum(r[3]["samples"] for r in fit_rows),"weights":w,"held":modes,
          "strengths":ranking,"strict_harm_bound":.001,"affected_minimum":150,"gain_floor":.001}
    save(output,report);print("held-out calibration",report["calibration"],flush=True)
    return w,ranking
