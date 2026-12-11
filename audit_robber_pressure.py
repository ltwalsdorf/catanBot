"""Audit the realized robber effects in independent engine games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
from board import TILES
from planning_counteroffer import possible_builds
from planning_robber_pressure import has_build
from run import Simulation
from simulator import COSTS
from train_robber_pressure import init,seats_for
import validate_strong as standard


def evaluate(cfg,job):
    i,seed,focal,strict=job
    s=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    tally=Counter()
    for _ in range(20000):
        if s.game.winner is not None:
            tally.update(games=1,wins=int(s.game.winner==focal))
            return tally
        bot,v=s.decision()
        actor=s.game.actor
        a=bot.choose(v)
        if actor!=focal or a.kind!="robber":
            s.advance(a);continue
        tile,victim=a.args
        tally["robber_moves"]+=1
        tally["blocked_own_production"]+=int(any(v.buildings[b] and v.buildings[b][0]==focal for b in TILES[tile]))
        own_goals=tuple(COSTS[k] for k in possible_builds(v,focal))
        if victim is None:
            s.advance(a);continue
        rival_goals=tuple(COSTS[k] for k in possible_builds(v,victim))
        tally["stole_card"]+=1
        before=has_build(s.game.players[victim].cards,rival_goals)
        tally["stole_from_public_leader"]+=int(v.scores[victim]==max(v.scores[p] for p in range(4) if p!=focal))
        nine=v.scores[victim]>=9
        tally["stole_from_nine"]+=int(nine)
        s.advance(a)
        disabled=before and not has_build(s.game.players[victim].cards,rival_goals)
        tally["removed_last_affordable_point_build"]+=int(disabled)
        tally["removed_last_point_build_at_nine"]+=int(disabled and nine)
        tally["own_build_newly_affordable"]+=int(not has_build(v.hand,own_goals) and has_build(s.game.players[focal].cards,own_goals))
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6179000);p.add_argument("--boards",type=int,default=36)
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
