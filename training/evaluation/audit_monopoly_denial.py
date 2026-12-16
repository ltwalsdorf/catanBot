"""Audit the posterior and matched mean-hand Monopoly denial on new boards."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from run import Simulation
from planning_monopoly_denial import lost_project,interruption
from planning_monopoly import options,take_count
from simulator import COSTS
import train_discard_horizon as core
from train_monopoly_denial import init
import validate_strong as standard

SEED=28955500
BOARDS=36


def job(arms,spec):
    i,focal=spec
    seed=SEED+i
    strict=(i//6+focal)%2==1
    out={}
    for name,cfg in arms.items():
        sim=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
        g=sim.game
        counts=Counter();first={};diagnosis=[]
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision()
            try:
                a=b.choose(v)
            except KeyError as e:
                if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                    return dict(seed=seed,seat=focal,strict=strict,censored=True)
                raise
            if v.seat==focal:
                counts[a.kind]+=1
                if v.phase=="main" and v.offer is None and not b.last_certificate and v.scores[focal]<9:
                    for opt in v.actions:
                        if opt.kind!="monopoly" or not take_count(v,opt.args[0]):continue
                        r=opt.args[0]
                        for i in range(4):
                            if i==focal or v.scores[i]<5 or not v.hand_sizes[i]:continue
                            goals=tuple((COSTS[k],1. if k in ("city","settlement") else .38) for k,_ in options(v,i))
                            belief=b.beliefs(i)
                            if not goals or not belief:continue
                            diagnosis.append([lost_project(tuple(g.players[i].cards),goals,r),
                                             interruption(belief,goals,r,False),interruption(belief,goals,r,True)])
                if v.phase=="main" and a.kind in ("settlement","city","buy"):
                    first.setdefault(a.kind,v.turn)
                if v.phase == "main" and v.offer is None and a.kind in ("road", "settlement", "city", "buy", "end", "offer", "bank"):
                    band = "early" if v.turn < 32 else "middle" if v.turn < 64 else "late"
                    counts[band+":"+a.kind]+=1
                counts["proof"]+=bool(b.last_certificate or b.last_winning_quote)
            sim.advance(a)
        if g.winner is None:return dict(seed=seed,seat=focal,strict=strict,censored=True)
        mine=g.score(focal,True)
        out[name]=dict(won=g.winner==focal,score=mine,turns=g.turn,
                       first=first,diagnosis=diagnosis,gap=g.score(g.winner,True)-mine,actions=counts,score_calls=getattr(sim.bots[focal],"evaluations",0),edits=getattr(sim.bots[focal],"edits",0),
                       awarded_road=g.road_award==focal,awarded_army=g.army_award==focal)
    return dict(seed=seed,seat=focal,strict=strict,arms=out)


def summarize(rows,arms):
    clean=[r["arms"] for r in rows if not r.get("censored")]
    ans={}
    for k in arms:
        both=[r for r in clean if not r[k]["won"] and not r["incumbent"]["won"]]
        now=Counter()
        for r in clean:now.update(r[k]["actions"])
        ans[k]=dict(wins=sum(r[k]["won"] for r in clean),both_lost=len(both),
                    both_lost_delta=sum(r[k]["score"]-r["incumbent"]["score"] for r in both),
                    both_lost_gap_delta=sum(r[k]["gap"]-r["incumbent"]["gap"] for r in both),
                    losses_at_8plus=sum(not r[k]["won"] and r[k]["score"]>=8 for r in clean),
                    cases=sum(len(r[k]["diagnosis"]) for r in clean),
                    mse=[sum((q[0]-q[i])**2 for r in clean for q in r[k]["diagnosis"])/max(1,sum(len(r[k]["diagnosis"]) for r in clean)) for i in (1,2)],
                    actions=now,score_calls=sum(r[k]["score_calls"] for r in clean),
                    edits=sum(r[k]["edits"] for r in clean),
                    awarded_road=sum(r[k]["awarded_road"] for r in clean),
                    awarded_army=sum(r[k]["awarded_army"] for r in clean))
    return dict(games=len(clean),censored=len(rows)-len(clean),arms=ans)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    docs=Path("docs");index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live);graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    cfg=report.get("candidate") or report["diagnostic_candidate"]
    weight=cfg["monopoly_denial"]["weight"]
    frozen={n:cfg for n,cfg in report["profiles"].items() if cfg["monopoly_denial"]["weight"]==weight}
    arms={"incumbent":champ,**frozen}
    with ProcessPoolExecutor(2,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(partial(job,arms),((i,f) for i in range(BOARDS) for f in range(4)),chunksize=2))
    audit=dict(seed=SEED,boards=BOARDS,arms=list(arms),rows=rows,
        ordinary=summarize([r for r in rows if not r["strict"]],arms),
        strict=summarize([r for r in rows if r["strict"]],arms))
    print({k:audit[k] for k in ("ordinary","strict")})
    a.output.write_text(json.dumps(audit,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
