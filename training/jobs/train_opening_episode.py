"""Learn first or return settlement choices from complete games."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_episode_rank import RESIDUAL_CAP
from planning_opening_episode import OpeningEpisodeRank,NAMES,ZERO,PRIOR_SWITCH
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import paired,save
import validate_strong as standard

BAND=31747000
MODE_STEP=1.5
RIDGE=.02
CLIP_COEF=.45


def play(job):
    board,seat,offset,strict,arm,beta=job
    sim=Simulation(board,core.seats_for(core._INCUMBENT,board,seat,standard.ORDERS[offset%6],strict),
                   resource_observers=True)
    sim.game.dice=dice(board ^ 0xA0D238F)
    phase="first" if (offset//6+seat)%2==0 else "return"
    actor=OpeningEpisodeRank(board,seat,beta,arm=="fit",phase) if arm!="incumbent" else None
    for _ in range(20000):
        g=sim.game
        if g.winner is not None:
            row=dict(board=board,seat=seat,offset=offset,strict=strict,arm=arm,winner=g.winner,
                     win=int(g.winner==seat),turn=g.turn,eligible=0 if actor is None else actor.eligible,
                     edits={} if actor is None else dict(actor.edits),vp=g.score(seat,True),
                     alternatives={} if actor is None else actor.alternatives,assigned_phase=phase)
            if arm=="fit":
                row.update(g=actor.g,fisher=actor.fisher)
            return row
        bot,v=sim.decision()
        locked=bool(getattr(bot,"cert_queue",()))
        anchor=bot.choose(v)
        sim.advance(anchor if actor is None else actor.select(bot,v,anchor,locked))
    raise RuntimeError("Unfinished prospective game")


def fit(rows):
    # Leave out the focal board's entire six-board block for the
    # terminal-reward baseline. No held games are loaded here.
    baselines=defaultdict(list)
    for r in rows:
        baselines[r["strict"],r["seat"],r["offset"]//6].append(r["win"])
    estimates={}
    for strict in (False,True):
        group=[r for r in rows if r["strict"]==strict]
        deltas=[]
        for r in group:
            other=[v for (s,seat,block),y in baselines.items() if s==strict and seat==r["seat"]
                   and block!=r["offset"]//6 for v in y]
            if not other:
                raise ValueError("Need board-disjoint baseline support")
            deltas.append(np.asarray(r["g"])*(r["win"]-np.mean(other)))
        estimates[strict]=(np.mean(deltas,axis=0),np.mean([r["fisher"] for r in group],axis=0))
    grad=np.mean([g for g,_ in estimates.values()],axis=0)
    curvature=np.mean([f for _,f in estimates.values()],axis=0)
    beta=np.clip(MODE_STEP*grad/(curvature+RIDGE),-CLIP_COEF,CLIP_COEF).round(10)
    return dict(coefficients=beta.tolist(),gradient=grad.tolist(),fisher=curvature.tolist(),
                strict_gradient=estimates[True][0].tolist(),ordinary_gradient=estimates[False][0].tolist(),
                fit_games=len(rows),feature_names=NAMES,step=MODE_STEP,diagonal_ridge=RIDGE,
                coef_bound=CLIP_COEF,prior_switch=PRIOR_SWITCH,residual_bound=RESIDUAL_CAP)


def summary(rows):
    out={}
    for strict in (False,True):
        group=[r for r in rows if r["strict"]==strict]
        by={}
        stats={}
        for arm in ("candidate","explore","incumbent"):
            data=[r for r in group if r["arm"]==arm]
            boards=defaultdict(list)
            edits=Counter(); available=Counter()
            for r in data:
                boards[r["board"]].append(r)
                edits.update(r["edits"])
                available.update(r["alternatives"])
            if not data or any(sorted(x["seat"] for x in r)!=list(range(4)) for r in boards.values()):
                raise ValueError("Incomplete paired board")
            by[arm]=[[b,sum(x["win"] for x in rr),4,0,sum(x["vp"] for x in rr)]
                     for b,rr in sorted(boards.items())]
            stats[arm]=dict(games=len(data),wins=sum(r["win"] for r in data),
                            eligible=sum(r["eligible"] for r in data),changes=sum(edits.values()),
                            by_family=dict(edits), offered_by_family=dict(available))
        out["strict" if strict else "ordinary"]=dict(arms=stats,
            vs_incumbent=paired(by["candidate"],by["incumbent"]),
            vs_untrained_exploration=paired(by["candidate"],by["explore"]))
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=BAND)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=144)
    p.add_argument("--ordinary-boards",type=int,default=108)
    p.add_argument("--strict-boards",type=int,default=48)
    a=p.parse_args()
    if a.fit_boards<12 or any(x<=0 or x%6 or x>=1000 for x in
                             (a.fit_boards,a.ordinary_boards,a.strict_boards)):
        p.error("require full six-board blocks and 12 minimum training boards")
    docs=Path("docs")
    records={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/records[CONTROL]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:raise ValueError("Wrong champion")
    graph=(docs/records["graph-imitation"]["path"]).read_bytes()
    meta=dict(head=check_output(["git","rev-parse","HEAD"],text=True).strip(),incumbent=CONTROL,
              incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),seed=a.seed,
              fit_boards_per_regime=a.fit_boards,ordinary_held_boards=a.ordinary_boards,
              strict_held_boards=a.strict_boards,
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              shared_actor_sha256=sha256(Path("training/policies/planning_episode_rank.py").read_bytes()).hexdigest(),
              policy_sha256=sha256(Path("training/policies/planning_opening_episode.py").read_bytes()).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest())
    checkpoint=a.output.with_suffix(".partial.json")
    rows={}
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text())
        if state["meta"]!=meta:raise ValueError("Incompatible checkpoint")
        rows={(r["board"],r["seat"],r["arm"]):r for r in state["rows"]}
    def run(pool,jobs,label):
        incomplete=[j for j in jobs if (j[0],j[1],j[4]) not in rows]
        for i,r in enumerate(pool.map(play,incomplete,chunksize=2),1):
            rows[r["board"],r["seat"],r["arm"]]=r
            if i%96==0 or i==len(incomplete):
                save(checkpoint,dict(meta=meta,rows=list(rows.values())))
                print(label,i,"of",len(incomplete),"new complete episodes",flush=True)
        return [rows[j[0],j[1],j[4]] for j in jobs]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        training=run(pool,[(a.seed+1000*strict+i,s,i,strict,"fit",ZERO)
                           for i in range(a.fit_boards) for strict in (False,True) for s in range(4)],"fit")
        config=fit(training)
        save(a.output.with_suffix(".model.json"),config)
        # Freeze once on training-only terminal outcomes, before invoking held games.
        test=run(pool,[(a.seed+2000+1000*strict+i,s,i,strict,k,beta)
                       for strict,n in ((False,a.ordinary_boards),(True,a.strict_boards)) for i in range(n)
                       for s in range(4) for k,beta in
                       (("candidate",tuple(config["coefficients"])),("explore",ZERO),("incumbent",ZERO))],"held")
    assert not ({r["board"] for r in training}&{r["board"] for r in test})
    outcome=summary(test)
    z=a.output.with_suffix(".episodes.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as g:
        g.write(json.dumps(rows and [rows[k] for k in sorted(rows)],separators=(",",":"),sort_keys=True).encode())
    record=dict(meta=meta,outcome=outcome,training_games=len(training),held_games=len(test),
                training_choices=sum(r["eligible"] for r in training),
                training_deviations=sum(sum(r["edits"].values()) for r in training),
                raw_sha256=sha256(z.read_bytes()).hexdigest(),
                model_sha256=sha256(a.output.with_suffix(".model.json").read_bytes()).hexdigest())
    save(a.output,record)
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(outcome,indent=2))


if __name__=="__main__":
    main()
