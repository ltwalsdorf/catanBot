"""Cross paid first moves with rival trade behavior from the identical observed position."""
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
from fit_dense_value import CONTROL,PIN
from run import Simulation
import train_discard_horizon as core
from train_expert_disagreement import locked,vector
from train_planning_v2 import save
from train_project_menu_rank import GOALS,PAID,propose
import validate_strong as standard

TAPES=4
METRICS=("win","focal_trades_first_lap","focal_rejects_first_lap",
         "focal_city_settlement_first_lap","focal_port_first_lap")


def change_rivals(sim,seat,strict):
    """Alter future trade decisions only; keep each current bot's accumulated state."""
    for i,b in enumerate(sim.bots):
        if i==seat:
            if isinstance(b,core.Conservative):
                raise ValueError("Unexpected wrapped focal bot")
            continue
        if strict and not isinstance(b,core.Conservative):
            sim.bots[i]=core.Conservative(b)
        elif not strict and isinstance(b,core.Conservative):
            sim.bots[i]=b.bot
    sim.observers=[(i,b.observe) for i,b in enumerate(sim.bots) if hasattr(b,"observe")]
    sim.observer_seats=tuple(i for i,_ in sim.observers)


def inject(s,action,seat,cutoff,counts):
    g=s.game
    collect=g.turn<cutoff
    n=len(g.events)
    o=g.offer
    if collect and action.kind in ("reject","cancel") and o and seat in (o.maker,o.target):
        counts[1]+=1
    s.advance(action)
    if collect:
        for event in g.events[n:]:
            k,data=event.kind,event.data
            if k=="trade" and seat in (data[0].maker,data[0].target):
                counts[0]+=1
            elif k=="build" and data[0]==seat and data[1] in ("city","settlement"):
                counts[2]+=1
            elif k=="bank_trade" and data[0]==seat:
                counts[3]+=1


def rollout(sim,memo,action,seat,strict,key):
    s=deepcopy(sim,dict(memo))
    change_rivals(s,seat,strict)
    s.game.dice=dice(key ^ 0x83157AF91)
    sampled_future(s.game,key ^ 0x6B2A8801F)
    cutoff=s.game.turn+8
    c=[0]*4
    inject(s,action,seat,cutoff,c)
    for _ in range(20000):
        if s.game.winner is not None:
            return [int(s.game.winner==seat),*c]
        b,v=s.decision()
        inject(s,b.choose(v),seat,cutoff,c)
    raise RuntimeError("Unfinished continuation")


def collect(args):
    seed,i,seat,strict=args
    order=i%6
    goal=GOALS[(i//6+seat)%3]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    row=dict(seed=seed,order=order,seat=seat,strict_source=strict,goal=goal,position=None)
    for _ in range(20000):
        if sim.game.winner is not None: return row
        b,v=sim.decision()
        q=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        option=None
        if (v.seat==seat and v.turn>=10 and not q and not locked(b) and v.phase=="main" and
            a.kind in PAID and v.offer is None and any(k.kind in PAID and k.kind!=a.kind for k in v.actions)):
            option=propose(b,v,a,goal)
        if not option:
            sim.advance(a)
            continue
        alt,u=option
        memo={}
        for other in sim.bots:
            m=getattr(getattr(other,"bot",other),"model",None)
            if m is not None:memo[id(m)]=m
        keys=[((seed*4+seat)*1024+v.turn)*16+k for k in range(TAPES)]
        outcomes=[[[rollout(sim,memo,j,seat,regime,k) for j in (a,alt)]
                   for regime in (False,True)] for k in keys]
        row["position"]=dict(turn=v.turn,x=vector(b,v,a,alt),u=u,tapes=keys,
                moves=[[j.kind,j.args] for j in (a,alt)],outcomes=outcomes)
        return row
    raise RuntimeError("Unfinished source trajectory")


def summarize(rows):
    groups={}
    for src in (False,True):
        source=[r for r in rows if r["strict_source"]==src]
        used=[r for r in source if r["position"]]
        result=[]
        for lo,hi in ((0,2),(2,4)):
            boards={r["seed"]:np.zeros((2,len(METRICS)),dtype=int) for r in source}
            sums=np.zeros((2,2,len(METRICS)),dtype=int)
            for r in used:
                outcomes=np.asarray(r["position"]["outcomes"][lo:hi],dtype=int).sum(axis=0)
                sums+=outcomes
                boards[r["seed"]]+=outcomes[:,1]-outcomes[:,0]
            d=sums[:,1]-sums[:,0]
            result.append(dict(simulations_per_arm=len(used)*(hi-lo),totals=sums.tolist(),
                move_effect=d.tolist(),strict_minus_ordinary=(d[1]-d[0]).tolist(),
                by_board_effect={str(seed):b.tolist() for seed,b in sorted(boards.items())}))
        observed=Counter(r["goal"] for r in used)
        groups["strict" if src else "ordinary"]=dict(scheduled=len(source),positions=len(used),
            goal_counts=dict(observed),tape_halves=result)
    return groups


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",default=32447000,type=int)
    p.add_argument("--boards",default=36,type=int)
    p.add_argument("--workers",default=7,type=int)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%18:
        p.error("Need complete seat, order, and goal rotation blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,metrics=METRICS,
        heads=["ordinary","strict"],arms=["incumbent_move","project_move"],
        champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        proposal_sha256=sha256(Path("training/jobs/train_project_menu_rank.py").read_bytes()).hexdigest(),
        base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest())
    meta=json.loads(json.dumps(meta))
    checkpoint=a.output.with_suffix(".partial.json")
    data={}
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text())
        if old["meta"]!=meta:raise ValueError("Incompatible checkpoint")
        data={(r["seed"],r["seat"],r["strict_source"]):r for r in old["rows"]}
    jobs=[(a.seed+i,i,s,strict) for i in range(a.boards) for strict in (False,True) for s in range(4)]
    pending=[j for j in jobs if (j[0],j[2],j[3]) not in data]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for i,r in enumerate(pool.map(collect,pending,chunksize=1),1):
            data[r["seed"],r["seat"],r["strict_source"]]=r
            if i%24==0 or i==len(pending):
                save(checkpoint,dict(meta=meta,rows=list(data.values())))
                print(i,"of",len(pending),"source trajectories",flush=True)
    ordered=[data[j[0],j[2],j[3]] for j in jobs]
    raw=a.output.with_suffix(".rollouts.json.gz")
    with raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as g:
        g.write(json.dumps(ordered,separators=(",",":")).encode())
    report=dict(meta=meta,source_trajectories=len(ordered),
        continuations=sum(bool(r["position"]) for r in ordered)*4*TAPES,groups=summarize(ordered),
        raw_sha256=sha256(raw.read_bytes()).hexdigest(),disposition="causal diagnostic; not a release candidate")
    save(a.output,report)
    checkpoint.unlink()
    for k,g in report["groups"].items():
        print(k,g["positions"],[(h["move_effect"],h["strict_minus_ordinary"]) for h in g["tape_halves"]],flush=True)


if __name__=="__main__":
    main()
