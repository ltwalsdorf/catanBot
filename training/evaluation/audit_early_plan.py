"""Measure temporary plan selections and actual early build actions on disjoint games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import argparse,json

from planning_early_plan import DefenseBot,eligible,MOVES
from planning_trade_defense import DefenseBot
from simulator import COSTS
from run import Simulation
from train_early_plan import init,seats_for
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
        bot,view=sim.decision()
        early=view.seat==focal and eligible(view) and view.turn<16
        before=getattr(bot,"early_start",None)
        if early:
            natural=DefenseBot.choose(deepcopy(bot),view)
        a=bot.choose(view)
        if early:
            plan=getattr(bot,"early_plan",None)
            if before is None and getattr(bot,"early_start",None) is not None:
                c["selected_"+(plan or "incumbent")]+=1
            if a!=natural:
                assert a.kind in MOVES and natural.kind in MOVES
                c["changed"]+=1
                c[f"{natural.kind}_to_{a.kind}"]+=1
            if a.kind in MOVES and a.kind!="end":
                c[f"early_{a.kind}_count"]+=1
                c[f"did_{a.kind}_by16"]=1
                if view.turn<8:c[f"did_{a.kind}_by8"]=1
        sim.advance(a)
    raise RuntimeError("Unfinished early plan audit")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6979000)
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
