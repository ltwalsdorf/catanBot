"""Isolate recipient choice from replacing a quote with a legal economic move."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

import numpy as np
from simulator import Action, covers
from train_planning_v2 import ci, save
import train_point_trade_recipient_rank as prev

src = prev.src
SEED = 39247000
TAPES = {"fit":3, "hold":5}
CAP = {"fit":16, "hold":12}


def economic(bot,v):
    # Do not replace an offer if an already-funded point could be protected instead.
    if any(a.kind in ("city","settlement") for a in v.actions):
        return None
    possible = [a for a in v.actions if a.kind in ("road","buy","bank","end")]
    return max(possible,key=lambda a:(bot.score(v,a),a.kind,a.args),default=None)


def readiness(bot, seat, take):
    # This posterior is the player's resource observer, not the simulator's actual hands.
    d = bot.beliefs(seat)
    return sum(w for h,w in d.items() if covers(h,take))/max(1e-12,sum(d.values()))


def menus(task, foldstep=None):
    seed,order,seat,strict = task
    s = src.c.source(*task)
    found = {}
    for i in range(20000):
        if s.game.winner is not None:
            if foldstep is not None:
                raise ValueError("Menu not reached")
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=found)
        b,v = s.decision()
        was = prev.locked(b)
        a = b.choose(v)
        if v.seat==seat and (foldstep is None or i==foldstep) and not was and not prev.locked(b):
            q = src.menu(v,a)
            if q is not None and (fallback:=economic(b,v)) is not None:
                q.update(step=i, fallback=[fallback.kind,list(fallback.args)],
                         p=[readiness(b,j,a.args[2]) for j in (q["anchor"],q["alternate"])])
                if foldstep is not None:
                    return s,a,fallback,prev.serial(q)
                found.setdefault(q["direction"],q)
                if len(found)==2:
                    return dict(seed=seed,order=order,seat=seat,strict=strict,menus=found)
        s.advance(a)
    raise ValueError("Unfinished census")


def without_quote(sim,a,key,seat):
    s = deepcopy(sim,prev.memory(sim))
    g = s.game
    g.dice = src.p.prior.dice(key ^ 0x734A61)
    prev.sampled_future(g,key ^ 0x442CBA)
    turn = g.turn
    g.validate(a)
    s.advance(a)
    built = False
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),0,0,int(built),g.turn]
        bot,v = s.decision()
        move = bot.choose(v)
        built |= v.turn==turn and v.seat==seat and move.kind in ("city","settlement")
        s.advance(move)
    raise ValueError("Unfinished no-quote branch")


def replay(job):
    fold,d,r = job
    task = tuple(r[k] for k in ("seed","order","seat","strict"))
    seed,order,seat,strict = task
    q = r["menus"][d]
    s,a,c,actual = menus(task,q["step"])
    if prev.serial(q)!=actual:
        raise ValueError("Menu not reproduced")
    b = Action("offer",(q["alternate"],*a.args[1:]))
    keys = [(seed*4+seat)*32+int(strict)*8+t for t in range(TAPES[fold])]
    return dict(seed=seed,order=order,seat=seat,strict=strict,direction=d, menu=q,keys=keys,
                triples=[[prev.branch(s,a,k,seat),prev.branch(s,b,k,seat),without_quote(s,c,k,seat)]
                         for k in keys])


def x(r):
    q=r["menu"]
    a,b=q["p"]
    return [a,b,b-a,q["turn"]/80, int(q["fallback"][0]=="end"),
            int(q["fallback"][0]=="bank"),int("city" in q["goals"])]


def fit(rows):
    result={}
    for g in sorted({prev.group(r) for r in rows}):
        panel=[r for r in rows if prev.group(r)==g]
        h=np.asarray([x(r) for r in panel])
        y=np.asarray([[mean(t[j][0]-t[0][0] for t in r["triples"]) for j in (1,2)] for r in panel])
        center=h.mean(axis=0)
        base=y.mean(axis=0)
        z=h-center
        w=np.linalg.solve(z.T@z+6*np.eye(z.shape[1]),z.T@(y-base))
        result[g]=dict(center=center.tolist(),base=base.tolist(),weights=w.tolist())
    return result


def pick(y):
    best=1+int(y[1]>y[0])
    return best if y[best-1]>.05 else 0


def summarize(rows,model):
    result={}
    for strict in (False,True):
        w=[0]*5
        closed,builds,edits=[0]*3,[0]*3,[0,0]
        pairs=0
        diffs=defaultdict(list)
        confirmation_menus=[0,0]
        for r in rows:
            if r["strict"]!=strict:
                continue
            f=model[prev.group(r)]
            baseline=pick(f["base"])
            ctx=pick(np.asarray(f["base"])+(np.asarray(x(r))-f["center"])@np.asarray(f["weights"]))
            edits[0]+=baseline!=0
            edits[1]+=ctx!=0
            for j in (0,1):
                confirmation_menus[j]+=any(t[j][1] for t in r["triples"])
            for t in r["triples"]:
                pairs+=1
                for j in range(3):
                    w[j]+=t[j][0]
                    closed[j]+=t[j][1]
                    builds[j]+=t[j][3]
                w[3]+=t[baseline][0]
                w[4]+=t[ctx][0]
                diffs[r["seed"]].append([t[ctx][0]-t[0][0],t[1][0]-t[2][0],t[ctx][0]-t[baseline][0]])
        result["strict" if strict else "ordinary"]=dict(
            n=pairs,wins=w,exact_closures=closed,confirmation_menus=confirmation_menus,builds=builds,edits=edits,
            ci95=[ci([mean(z[j] for z in xs) for xs in diffs.values()]) for j in range(3)])
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    args=p.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (src.p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=src.p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    hashes,results={},{}
    prev.CAP.update(CAP)
    with ProcessPoolExecutor(args.workers,initializer=src.p.prior.init,
                             initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        for fold,offset in (("fit",0),("hold",2000)):
            tasks=((SEED+offset+i,i%6,s,t) for i in range(48) for s in range(4) for t in (False,True))
            rows=list(pool.map(menus,tasks,chunksize=2))
            hashes[fold+"_census"]=src.c.write_raw(args.output.with_suffix(f".{fold}.census.json.gz"),rows)
            print(fold,"census",sum(len(r["menus"]) for r in rows),flush=True)
            out=[]
            for r in pool.map(replay,prev.select(rows,fold),chunksize=1):
                out.append(r)
                if len(out)%16==0:
                    print(fold,len(out),flush=True)
            hashes[fold]=src.c.write_raw(args.output.with_suffix(f".{fold}.json.gz"),out)
            if fold=="fit":
                model=fit(out)
                save(args.output.with_suffix(".model.json"),model)
            results[fold]=summarize(out,model)
    o,s=(results["hold"][v] for v in ("ordinary","strict"))
    passed=o["ci95"][0][0]>0 and o["ci95"][2][0]>0 and s["wins"][4]>=max(s["wins"][0],s["wins"][3])
    save(args.output,dict(seed=SEED,tapes=TAPES,caps=CAP,hashes=hashes,results=results,diagnostic_pass=passed,
                         base=check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(results,"pass:",passed,flush=True)


if __name__=="__main__":
    main()
