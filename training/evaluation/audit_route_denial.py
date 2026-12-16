"""Replay every claimed certificate against the real simulator; use a fresh panel."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import argparse,json

from planning_trade_defense import DefenseBot
from planning_route_denial import estimate,options
from planning_certified_finish import certificate as short_certificate
from run import Simulation
from train_route_denial import init,seats_for
import validate_strong as standard


def evaluate(cfg,job):
    i,seed,focal,strict=job
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    game=sim.game
    c=Counter()
    for _ in range(20000):
        if game.winner is not None:
            c.update(games=1,wins=int(game.winner==focal),end_vp=game.score(focal,True))
            return c
        bot,v=sim.decision()
        candidate_path=v.seat==focal and hasattr(bot,"last_certificate")
        probe=deepcopy(bot) if candidate_path and v.scores[focal]>=7 else None
        if v.seat==focal and v.phase=="robber":
            anchor=DefenseBot.choose(deepcopy(bot),v)
            potential=options(bot,v,anchor)
            c["robber_moves"]+=1
            c["robber_funded_opportunities"]+=bool(potential)
        a=bot.choose(v)
        if v.seat==focal and v.phase=="robber":
            if a!=anchor:
                c["changed_robber"]+=1
                _,d,_=next(alt for alt in potential if alt[0]==a)
                c["removed_funded_routes_probability_delta"]+=d[7]
                c["target_turn_weighted_delta"]+=d[8]
        if candidate_path and bot.last_certificate:
            line=bot.last_certificate
            c["verified_lines"]+=1
            c["extension_only"]+=not bool(short_certificate(v,3,True,220))
            c["includes_road_building"]+=any(x.kind=="roads" for x in line)
            c["late_dev"]+=any(x.kind in ("plenty","monopoly","roads") for x in line[1:])
            c[f"proof_depth_{len(line)}"]+=1
            c[f"first_{a.kind}"]+=1
            c["changed_first"]+=DefenseBot.choose(probe,v)!=a
            assert game.active==focal and game.actor==focal and v.offer is None
            shadow=deepcopy(game)
            rng=shadow.rng.getstate()
            for x in line:
                assert shadow.winner is None and shadow.active==focal and shadow.actor==focal
                assert x.kind in ('road','city','settlement','bank','roads','plenty','monopoly','knight')
                shadow.validate(x)
                shadow.step(x)
                shadow.check_invariants()
            assert shadow.winner==focal,"A claimed win did not hold in the actual engine"
            assert rng==shadow.rng.getstate(),"A claimed deterministic line consumed randomness"
        sim.advance(a)
    raise RuntimeError("Unfinished certified finish audit")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=7379000)
    p.add_argument("--boards",type=int,default=48)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text());control=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for mode,strict in (("ordinary",False),("conservative",True)):
            jobs=[(i,a.seed+i+500*strict,f,strict) for i in range(a.boards) for f in range(4)]
            for name,cfg in (("incumbent",control),("candidate",r["candidate"])):
                tally=Counter()
                for v in pool.map(partial(evaluate,cfg),jobs,chunksize=2):tally.update(v)
                out.setdefault(mode,{})[name]=dict(sorted(tally.items()))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":main()
