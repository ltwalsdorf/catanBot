"""Test whether exact affordable follow-ups add signal to an immediate move ranker."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial,score,steps,advance
from planning_economy_beam import access
from simulator import COSTS,covers,bank_rate
from train_coverage_first_rank import source,capture,packed,write_raw
from train_expert_disagreement import branch,locked
from train_distinct_turn_plans import memory
from train_planning_v2 import save
from train_project_menu_rank import pay
from train_spend_prefix_curriculum import key,design

SEED=42347000
FIT=42
HOLD=48
TAPES=3
NAMES=("city","settlement","road","bank","buy")


def followups(v,root,a):
    """Exact deterministic public options after taking a legal first action."""
    if a.kind=="end":
        return (0.,)*10
    p=v.seat
    q=pay(v,root,a)
    deck=v.development_remaining-int(a.kind=="buy")
    options=tuple(steps(q,p,v.board))
    counts=Counter(m.kind for m in options)
    counts["buy"]=int(deck>0 and covers(q.hand,COSTS["buy"]))
    # Distinct structural or hand states, rather than edge-count inflation.
    seen={advance(q,p,v.board,m) for m in options}
    base=score(q,p)
    return (len(seen)/16,*[min(5,counts[k])/5 for k in NAMES],
            max((score(z,p)-base for z in seen),default=0),
            max((len(access(z.buildings,z.roads,p)) for z in seen),default=0)/8,
            max((sum(4-bank_rate(v.board.ports,z.buildings,p,i) for i in range(5))
                 for z in seen),default=0)/10,
            sum(counts[k]>0 for k in NAMES)/5)


def collect(job):
    seed,order,seat,strict=job
    sim=source(*job)
    g=sim.game
    floor=12+4*(key(seed,seat)%6)
    for step in range(20000):
        if g.winner is not None or g.turn>=60:
            return dict(job=job,case=None)
        bot,v=sim.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and v.turn>=floor and not guard and not locked(bot):
            d=capture(bot,v,a,{},step)
            if d:
                name=min(d,key=lambda m:key(seed,seat,step,m))
                c=d[name]
                b=next(m for m in v.actions if packed(m)==c["actions"][1])
                g.validate(a)
                g.validate(b)
                start=initial(v)
                sa,sb=(followups(v,start,m) for m in (a,b))
                x=[w-z for z,w in zip(sa,sb,strict=True)]
                tapes=[(key(seed,seat,step)&((1<<43)-1))*8+i for i in range(TAPES)]
                memo=memory(sim)
                terminal=[[branch(sim,memo,m,k,seat) for m in (a,b)] for k in tapes]
                return dict(job=job,case={**c,"followup":x,"options":[sa,sb],
                                         "direction":name,"rollouts":terminal})
        sim.advance(a)
    raise RuntimeError("Source trajectory failed to terminate")


def predictors(case,exact):
    x=design(case)
    return [*x,*case["followup"]] if exact else x


def targets(c):
    return sum(b[0]-a[0] for a,b in c["rollouts"])/TAPES


def fit(rows,exact):
    x=np.asarray([predictors(r["case"],exact) for r in rows if r["case"]])
    y=np.asarray([targets(r["case"]) for r in rows if r["case"]])
    scale=np.sqrt(np.maximum(np.mean(x*x,axis=0),.03))
    z=x/scale
    w=np.linalg.solve(z.T@z+35*np.eye(x.shape[1]),z.T@y)
    return dict(scale=scale.tolist(),weights=w.tolist())


def metrics(rows,models):
    out={}
    for strict in (False,True):
        cases=[r["case"] for r in rows if r["case"] and r["job"][3]==strict]
        y=np.asarray([targets(c) for c in cases])
        m=dict(cases=len(cases),directions=dict(Counter(c["direction"] for c in cases)),
               neutral=float(np.mean(y*y)),
               changed_options=sum(any(c["followup"]) for c in cases))
        for arm,model in models.items():
            x=np.asarray([predictors(c,arm=="exact") for c in cases])
            p=(x/model["scale"])@np.asarray(model["weights"])
            chosen=p>=.04
            m[arm]=dict(mse=float(np.mean((y-p)**2)),selected=int(sum(chosen)),
                        win_delta=sum(b[0]-a[0] for yes,c in zip(chosen,cases,strict=True) if yes
                                      for a,b in c["rollouts"]))
        out[str(int(strict))]=m
    return out


def advances(stats):
    return all(d["exact"]["selected"]>=12 and d["exact"]["mse"]<min(d["neutral"],d["immediate"]["mse"])
               and d["exact"]["win_delta"]>=max(0,d["immediate"]["win_delta"])+3 for d in stats.values())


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
    report=dict(seed=SEED,fit_boards=FIT,held_boards=HOLD,tapes=TAPES,
        base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pins={k:sha256(v).hexdigest() for k,v in dict(simulator=Path("simulator.py").read_bytes(),
                   champ=champ,graph=graph,job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        data={}
        for group,offset,n in (("fit",0,FIT),("hold",2000,HOLD)):
            jobs=[(SEED+offset+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)]
            data[group]=list(pool.map(collect,jobs,chunksize=2))
            if group=="fit":
                m={k:fit(data["fit"],k=="exact") for k in ("immediate","exact")}
                path=a.output.with_suffix(".models.json")
                save(path,m)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
                print("Fit frozen",report["model_sha256"],flush=True)
    report["raw_sha256"]=write_raw(a.output.with_suffix(".games.json.gz"),data)
    report["rollouts"]=sum(2*TAPES*bool(r["case"]) for x in data.values() for r in x)
    report["fit_cases"]=sum(bool(r["case"]) for r in data["fit"])
    report["held"]=metrics(data["hold"],m)
    report["passed"]=advances(report["held"])
    save(a.output,report)
    print(report)


if __name__=="__main__":
    main()
