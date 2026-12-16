"""Measure setup choices and resulting portfolios on independent full games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import argparse,json

from planning_opening_denial import options,stats
from planning_trade_defense import DefenseBot
from planning_snake import board_features,legal_mask,read_snake
from run import Simulation
from train_opening_denial import init,seats_for
import validate_strong as standard


def evaluate(cfg,job):
    i,seed,focal,strict=job
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    game=sim.game
    c=Counter()
    placements=[[] for _ in range(4)]
    for _ in range(20000):
        if game.winner is not None:
            c.update(games=1,wins=int(game.winner==focal),end_vp=game.score(focal,True))
            return c
        bot,view=sim.decision()
        if view.phase=="setup_settlement":
            if view.seat==focal:
                natural=DefenseBot.choose(deepcopy(bot),view)
                offers=options(bot,view,natural)
                a=bot.choose(view)
                c["opportunities"]+=bool(offers)
                c["changed_first" if len(placements[focal])==0 else "changed_second"]+=a!=natural
                if a!=natural:
                    _,diff,denial=next(item for item in offers if item[0]==a)
                    c["projected_denial_sum"]+=denial
                    c["own_projected_change_sum"]+=diff[0]
                    assert diff[0]>=-.48000001 and diff[1]>=-.63000001
            else:
                a=bot.choose(view)
            placements[view.seat].append(a.args[0])
        else:
            a=bot.choose(view)
        sim.advance(a)
        if len(sim.actions)==16:
            assert all(len(v)==2 for v in placements)
            p=board_features(game.board)
            m=legal_mask(game.buildings)
            snake=read_snake(cfg["snake"])
            x=[stats(game.board,p,row,tuple(game.players[s].cards),m,snake,s==focal)
               for s,row in enumerate(placements)]
            c["own_pair_sum"]+=x[focal][0]
            c["own_launch_sum"]+=x[focal][3]
            c["rival_best_pair_sum"]+=max(x[s][0] for s in range(4) if s!=focal)
            c["rival_mean_pair_sum"]+=sum(x[s][0] for s in range(4) if s!=focal)/3.
    raise RuntimeError("Unfinished opening audit")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6779000)
    p.add_argument("--boards",type=int,default=36)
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
