"""Match training budgets while varying which live spend trajectories supply labels."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from collect_search_teacher import init
from train_coverage_first_rank import source,write_raw,capture,packed
from train_expert_disagreement import branch,locked
from train_distinct_turn_plans import memory
from train_planning_v2 import save
from fit_dense_value import CONTROL,PIN

SEED=42247000
TAPES=2
FAMILIES=("city","settlement","road","bank","buy","end")
FIT=48
HOLD=48


def active(v,a):
    return (v.phase=="main" and v.offer is None and a.kind in FAMILIES
            and max(v.scores)<9 and 2<=v.scores[v.seat]<=7)


def explore(bot,v,a,mode):
    if not active(v,a) or a.kind in ("city","settlement"):
        return a
    base=bot.score(v,a)
    if base>=100:
        return a
    priority=({"city":6,"settlement":5,"bank":4,"end":3,"road":2,"buy":1} if mode==1 else
              {"city":6,"settlement":5,"buy":4,"road":3,"bank":2,"end":1})
    pool=[(priority[m.kind],z,m.kind,m.args,m) for m in v.actions
          if m.kind in priority and (z:=bot.score(v,m))<100 and z>=base-5]
    return max(pool)[-1] if pool else a


def key(*v):
    return int.from_bytes(sha256(repr(v).encode()).digest()[:8],"big")


def action_labels(sim,seat,seed,step,a,b):
    memo=memory(sim)
    tapes=[(key(seed,seat,step)&((1<<43)-1))*8+i for i in range(TAPES)]
    return [[branch(sim,memo,m,k,seat) for m in (a,b)] for k in tapes]


def collect(job):
    seed,order,seat,strict,mode=job
    sim=source(seed,order,seat,strict)
    g=sim.game
    edits=0
    changed_turn=-1
    lower=24+4*(key(seed,seat)%4)
    for step in range(20000):
        if g.winner is not None or g.turn>=56:
            return dict(job=job,edits=edits,case=None)
        bot,v=sim.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not guard and not locked(bot):
            if mode and 6<=v.turn<24 and changed_turn!=v.turn:
                b=explore(bot,v,a,mode)
                if b!=a:
                    g.validate(b)
                    changed_turn=v.turn
                    edits+=1
                    a=b
            elif v.turn>=lower and (not mode or edits):
                options=capture(bot,v,a,{},step)
                # Rank one legal alternative independent of both branches' labels.
                if options:
                    direction=min(options,key=lambda d:key(seed,seat,step,d))
                    case=options[direction]
                    b=next(m for m in v.actions if packed(m)==case["actions"][1])
                    g.validate(b)
                    return dict(job=job,edits=edits,case={**case,"direction":direction,
                                "rollouts":action_labels(sim,seat,seed,step,a,b)})
        sim.advance(a)
    raise ValueError("Source trajectory failed to terminate")


def align(base,alt):
    """Keep exactly matched seed, seat, order and style budgets."""
    assert all(b["job"][:4]==a["job"][:4] for b,a in zip(base,alt,strict=True))
    both=[(b,a) for b,a in zip(base,alt,strict=True) if b["case"] and a["case"]]
    return [[b for b,_ in both],[a if (a["job"][0]+a["job"][2])%2 else b for b,a in both]]


def design(case):
    x=case["x"]
    action_delta=x[-7:-1]
    return [1.,*x,*(v*c for v in action_delta for c in x[1:5])]


def target(case):
    return sum(b[0]-a[0] for a,b in case["rollouts"])/TAPES


def fit(rows):
    x=np.asarray([design(r["case"]) for r in rows])
    y=np.asarray([target(r["case"]) for r in rows])
    norm=np.sqrt(np.maximum(np.mean(x*x,axis=0),.03))
    z=x/norm
    w=np.linalg.solve(z.T@z+35*np.eye(x.shape[1]),z.T@y)
    return dict(scale=norm.tolist(),weights=w.tolist())


def metrics(rows,models):
    ans={}
    for strict in (False,True):
        pool=[r["case"] for r in rows if r["job"][3]==strict and r["case"]]
        y=np.asarray([target(c) for c in pool])
        x=np.asarray([design(c) for c in pool])
        summary=dict(cases=len(pool),directions=dict(Counter(c["direction"] for c in pool)),
                     neutral=float(np.mean(y*y)),anchor=sum(a[0] for c in pool for a,b in c["rollouts"]))
        for k,m in models.items():
            p=(x/m["scale"])@np.asarray(m["weights"])
            chosen=p>=.04
            summary[k]=dict(mse=float(np.mean((y-p)**2)),selected=int(sum(chosen)),
                            win_delta=int(np.sum(y[chosen])*TAPES))
        ans[str(int(strict))]=summary
    return ans


def qualifies(held):
    return all(r["mixed"]["selected"]>=12 and r["mixed"]["mse"]<min(r["neutral"],r["anchor_only"]["mse"])
               and r["mixed"]["win_delta"]>=max(0,r["anchor_only"]["win_delta"])+3
               for r in held.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    catalog={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong champion")
    meta=dict(seed=SEED,fit_boards=FIT,held_boards=HOLD,tapes=TAPES,
              base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              pins={k:sha256(v).hexdigest() for k,v in dict(simulator=Path("simulator.py").read_bytes(),
                    champ=champ,graph=graph,job=Path(__file__).read_bytes()).items()})
    base=[(SEED+i,i%6,s,b,0) for i in range(FIT) for s in range(4) for b in (False,True)]
    alt=[(*r[:4],1+(r[0]//2+r[2])%2) for r in base]
    held=[(SEED+2000+i,i%6,s,b,0) for i in range(HOLD) for s in range(4) for b in (False,True)]
    with ProcessPoolExecutor(a.workers,initializer=init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        data={}
        for name,jobs in (("anchor",base),("explore",alt)):
            data[name]=list(pool.map(collect,jobs,chunksize=2))
        ca,cm=align(data["anchor"],data["explore"])
        models={"anchor_only":fit(ca),"mixed":fit(cm)}
        path=a.output.with_suffix(".models.json")
        save(path,models)
        meta["models_sha256"]=sha256(path.read_bytes()).hexdigest()
        meta["fit_rows"]=len(ca)
        meta["explore_rows"]=sum(r["job"][4]!=0 for r in cm)
        print("frozen curriculum fit",meta,flush=True)
        data["hold"]=list(pool.map(collect,held,chunksize=2))
    meta["raw_sha256"]=write_raw(a.output.with_suffix(".games.json.gz"),data)
    meta["rollouts"]=sum(2*TAPES*bool(r["case"]) for z in data.values() for r in z)
    meta["held"]=metrics(data["hold"],models)
    meta["qualified"]=qualifies(meta["held"])
    save(a.output,meta)
    print(meta,flush=True)


if __name__=="__main__":
    main()
