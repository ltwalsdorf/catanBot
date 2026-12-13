"""Track actual completed trades, purchases and build actions in fresh games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json

from run import Simulation
from train_trade_leader import init,seats_for
import validate_strong as standard


def evaluate(cfg,job):
    i,seed,focal,strict=job
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    stats=Counter()
    for _ in range(20000):
        if sim.game.winner is not None:
            stats.update(games=1,wins=int(sim.game.winner==focal),turns=sim.game.turn,
                         end_vp=sim.game.score(focal,True))
            return stats
        bot,view=sim.decision()
        actor=sim.game.actor
        current=sim.game.offer
        act=bot.choose(view)
        if actor==focal and view.phase=="main":
            if act.kind in ("bank","buy","city","settlement","road","offer","counter"):
                stats[act.kind]+=1
        if act.kind=="confirm" and current is not None and focal in (current.maker,current.target):
            give,take=(current.give,current.take) if focal==current.maker else (current.take,current.give)
            stats["closed_player_trades"]+=1
            net=sum(take)-sum(give)
            if net>0:
                stats.update(premiums_received=1,premium_cards_received=net)
            if net<0:
                stats.update(premiums_paid=1,premium_cards_paid=-net)
        sim.advance(act)
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=5979000)
    p.add_argument("--boards",type=int,default=36)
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
