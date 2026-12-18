"""Compare sequential versus event-matched theft randomness for paired move labels."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from subprocess import check_output

import numpy as np

from collect_future_world_teacher import sampled_future
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from simulator import Action
import train_coverage_first_rank as core
from train_distinct_turn_plans import memory
from train_expert_disagreement import RIDGE,locked,predict
from train_planning_v2 import save

ARMS=("legacy","event")
FIT_TAPES=10
KINDS=core.KINDS
CAP={"fit":12,"hold":8}
FLOOR={"fit":10,"hold":7}
TAPES=8
MARGIN=.035


census_job=core.census_job


def schedule(census):
    groups={f:core.rows_by_direction(rows) for f,rows in census.items()}
    counts={f:core.count(g) for f,g in groups.items()}
    fit_g=groups["fit"]
    chosen=sorted((d for d,g in fit_g.items() if all(len(g.get(b,()))>=FLOOR["fit"] for b in (False,True))),
                  key=lambda d:(-min(len(fit_g[d][b]) for b in (False,True)),d))[:2]
    report=dict(counts=counts,directions=chosen)
    pools={}
    for f,g in groups.items():
        used=set(); picks=[]
        for d in chosen:
            for strict in (False,True):
                rows=sorted(g.get(d,{}).get(strict,[]),key=lambda r:sha256(
                    f"{d}/{r['seed']}/{r['seat']}/{strict}".encode()).digest())
                seats=set()
                board_load=Counter()
                seat_load=Counter()
                while rows:
                    r=min(rows,key=lambda z:(board_load[z["seed"]],seat_load[z["seat"]]))
                    rows.remove(r)
                    ident=(r["seed"],r["seat"],r["strict"])
                    if ident in used: continue
                    seats.add(ident)
                    used.add(ident)
                    board_load[r["seed"]]+=1
                    seat_load[r["seat"]]+=1
                    picks.append(r)
                    if len(seats)>=CAP[f]: break
                if len(seats)<FLOOR[f] or len({x[0] for x in seats})<FLOOR[f]//2:
                    return report,{}
        pools[f]=picks
    return report,pools if chosen else {}


class RobberyStream:
    """Intercept only the simulator's one-card weighted theft draw."""
    def __init__(self,sequential,key,matching):
        self.seq=sequential
        self.key=key
        self.matching=matching
        self.allowed=None
        self.history=[]
        self.seen=set()

    def choices(self,population,weights):
        tag=self.allowed
        if (tag is None or tag in self.seen or list(population)!=list(range(5)) or
                len(weights)!=5 or any(type(w)!=int or w<0 for w in weights) or not sum(weights)):
            raise ValueError("Unexpected game RNG draw")
        self.seen.add(tag)
        self.history.append(tag)
        t,s,c=tag
        seed=int.from_bytes(sha256(f"ch352:{self.key}:{t}:{s}:{c}".encode()).digest(),"big")
        stream=Random(seed) if self.matching else self.seq
        return stream.choices(population,weights)


def branch(sim,a,key,seat,mode):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x326D59)
    sampled_future(g,key^0x326D3A)
    g.rng=stream=RobberyStream(g.rng,key,mode=="event")
    g.validate(a)
    s.advance(a)
    cause=None
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,stream.history]
        b,v=s.decision()
        move=b.choose(v)
        if move.kind=="knight":
            cause=0
        if move.kind=="robber":
            if cause not in (0,1):
                raise ValueError("Unclassified robbery")
            stream.allowed=(g.turn,g.active,cause)
        s.advance(move)
        stream.allowed=None
        if move.kind=="roll":
            cause=1 if g.previous_roll==7 else None
        if move.kind in ("robber","skip","end"):
            cause=None
    raise ValueError("Unfinished continuation")


def labels(job):
    f,r=job
    sim=core.source(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            sim.advance(a)
    q=core.capture(bot,v,a,{},i)
    if v.seat!=r["seat"] or prior or locked(bot) or p!=q.get(r["direction"]):
        raise ValueError("Exact source prefix did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    base=(((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i)*32
    keys=list(range(base,base+(FIT_TAPES if f=="fit" else TAPES)))
    out={mode:[[branch(sim,j,t,r["seat"],mode) for j in (a,b)] for t in keys]
         for mode in (ARMS if f=="fit" else ("legacy",))}
    return {**r,"position":{**p,"tapes":keys,"outcomes":out}}


def target(p,key):
    return float(np.mean([b[0]-a[0] for a,b in p["outcomes"][key]]))


def train(rows,key):
    ps=[r["position"] for r in rows]
    x=np.asarray([r["x"] for r in ps])
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.10)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    y=np.asarray([target(r,key) for r in ps])
    reg=np.diag([RIDGE/4]+[RIDGE]*x.shape[1])
    w=np.linalg.solve(z.T@z/len(z)+reg,z.T@y/len(z))
    return dict(center=center.tolist(),scale=scale.tolist(),weights=w.tolist(),fit_positions=len(x))


def metrics(rows,models):
    results={}
    for r in rows:
        p=r["position"]
        prefix=str(r["strict"]).lower()
        cell=results.setdefault(prefix,dict(n=0,edits=Counter(),wins=Counter(),halves=[Counter(),Counter()],
                                            by_direction={}))
        use={k:int(predict(models[k],p["x"])>=MARGIN) for k in ARMS}
        cell["edits"].update(use)
        cell["edits"]["disagree"]+=use["legacy"]!=use["event"]
        d=cell["by_direction"].setdefault(r["direction"],Counter())
        for i,pair in enumerate(p["outcomes"]["legacy"]):
            cell["n"]+=1
            for name,j in (dict(anchor=0,always=1)|use).items():
                cell["wins"][name]+=pair[j][0]
                cell["halves"][i//4][name]+=pair[j][0]
                d[name]+=pair[j][0]
    return results


def ready(r):
    return all(g["edits"]["event"]>=4 and g["edits"]["disagree"]>=3 and
               g["wins"]["event"]>max(g["wins"][k] for k in ("anchor","legacy")) and
               all(h["event"]>=h["anchor"] for h in g["halves"])
               for g in r.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=37147000)
    p.add_argument("--boards",type=int,default=60)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6: p.error("Use complete order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=PIN: raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,fit_tapes=FIT_TAPES,
              champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for f,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,j,b) for i in range(a.boards) for b in (False,True) for j in range(4)]
            census[f]=list(pool.map(census_job,jobs))
            print("census",f,len(census[f]),flush=True)
        gate,chosen=schedule(census)
        r=dict(meta=meta,gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
               labelled=bool(chosen),diagnostic_pass=False,
               plan_sha256=core.write_raw(a.output.with_suffix(".plan.json.gz"),chosen))
        print("frozen directions",gate["directions"],{k:len(v) for k,v in chosen.items()},flush=True)
        if chosen:
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(labels,[(f,r) for r in chosen[f]]))
                print("labelled",f,len(z[f]),flush=True)
                if f=="fit":
                    models={k:train(z[f],k) for k in ARMS}
                    mp=a.output.with_suffix(".model.json")
                    save(mp,models)
            r.update(hold=metrics(z["hold"],models),model_sha256=sha256(mp.read_bytes()).hexdigest(),
                     rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z))
            r["diagnostic_pass"]=ready(r["hold"])
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
