"""Observe real settlement contests in fresh games, not as policy input."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
from planning_settlement_race import accessible_rivals
from run import Simulation
from simulator import COSTS,covers
from train_settlement_race import init,seats_for
import validate_strong as standard


def evaluate(cfg,job):
    i,seed,focal,strict=job
    s=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    tally=Counter()
    for _ in range(20000):
        if s.game.winner is not None:
            tally.update(games=1,wins=int(s.game.winner==focal))
            return tally
        bot,v=s.decision();actor=s.game.actor;a=bot.choose(v)
        if actor==focal and v.phase=="main" and v.offer is None:
            actions=[x for x in v.actions if x.kind=="settlement"]
            if actions:
                # Hidden hands are read only here, to audit realized exposure.
                contests={}
                for x in actions:
                    dest=x.args[0]
                    r=accessible_rivals(v,dest)
                    ready=any(covers(s.game.players[p].cards,COSTS["settlement"]) for p in r)
                    contests[x]=(r,ready)
                tally["settlement_decisions"]+=1
                tally["had_contested_option"]+=int(any(r for r,q in contests.values()))
                tally["had_rival_ready_option"]+=int(any(q for r,q in contests.values()))
                if a in contests:
                    r,q=contests[a]
                    tally["built_settlement"]+=1
                    tally["took_contested_option"]+=int(bool(r))
                    tally["took_rival_ready_option"]+=int(q)
                    tally["took_direct_contest"]+=int(any(a.args[0] in locs for locs in r.values()))
        s.advance(a)
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6279000);p.add_argument("--boards",type=int,default=36)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text());control=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for label,strict in (("ordinary",False),("conservative",True)):
            for n,c in (("incumbent",control),("candidate",r["candidate"])):
                jobs=((i,a.seed+i+500*strict,focal,strict) for i in range(a.boards) for focal in range(4))
                stats=Counter()
                for x in pool.map(partial(evaluate,c),jobs,chunksize=2):stats.update(x)
                out.setdefault(label,{})[n]=dict(sorted(stats.items()))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))

if __name__=="__main__":main()
