"""Count actual focal conversions and affordability after legal engine actions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json

from planning_bank_conversion import certain_win,context
from simulator import COSTS,covers
from run import Simulation
from train_bank_conversion import init,seats_for
import validate_strong as standard


def evaluate(c,job):
    i,seed,focal,strict=job
    s=Simulation(seed,seats_for(c,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    tally=Counter()
    for _ in range(20000):
        if s.game.winner is not None:
            tally.update(games=1,wins=int(s.game.winner==focal))
            return tally
        bot,view=s.decision()
        action=bot.choose(view)
        if s.game.actor!=focal or view.offer is not None:
            s.advance(action)
            continue
        force=certain_win(bot,view)
        if force is not None:
            tally["one_trade_win_opportunity"]+=1
            tally["one_trade_win_selected"]+=int(action==force)
        if action.kind=="bank":
            rate=s.game.rate(focal,action.args[0])
            goals,_=context(view)
            s.advance(action)
            after=tuple(s.game.players[focal].cards)
            tally[f"paid_{rate}"]+=1
            for k in goals:
                if not covers(view.hand,COSTS[k]) and covers(after,COSTS[k]):
                    tally[f"unlocked_{k}"]+=1
        else:
            s.advance(action)
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=5779000)
    p.add_argument("--boards",type=int,default=32)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    control=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        for label,strict in (("ordinary",False),("conservative",True)):
            for n,c in (("incumbent",control),("candidate",r["candidate"])):
                jobs=((i,a.seed+i+500*strict,focal,strict) for i in range(a.boards) for focal in range(4))
                counts=Counter()
                for x in pool.map(partial(evaluate,c),jobs,chunksize=2):
                    counts.update(x)
                out.setdefault(label,{})[n]=dict(sorted(counts.items()))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))

if __name__=="__main__":main()
