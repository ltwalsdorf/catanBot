"""Check premium trade decisions on separate, matched whole-game paths."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from run import Simulation
from train_trade_premium import init, seats_for
import validate_strong as standard


def audit(pages, report, seed, boards):
    roster={v["id"]:v for v in json.loads((pages/"bots.json").read_text())}
    base=report["incumbent_config"]
    init(str(pages/"runtime"),base,(pages/roster["graph-imitation"]["path"]).read_bytes())
    result={}
    for desc,config in (("candidate",report["candidate"]),("incumbent",base)):
        stats=Counter()
        for i in range(boards):
            for f in range(4):
                sim=Simulation(seed+i,seats_for(config,seed+i,f,standard.ORDERS[i%6]),
                               resource_observers=True)
                pending=None
                for _ in range(20000):
                    if sim.game.winner is not None:
                        break
                    actor=sim.game.actor
                    bot,view=sim.decision()
                    a=bot.choose(view)
                    if actor==f and view.offer and any(x.kind=="counter" for x in view.actions):
                        stats["counter_decisions"]+=1
                    if a.kind in ("offer","counter"):
                        _,give,take=a.args
                        if actor==f and sum(give)==1 and sum(take) in (2,3):
                            sim.game.validate(a)
                            stats[f"{a.kind}_1_for_{sum(take)}"]+=1
                            pending=a.kind
                        else:
                            pending=None
                    if pending and a.kind in ("trade","reject","confirm","cancel"):
                        if a.kind=="confirm":
                            stats[f"completed_{pending}"]+=1
                        pending=None
                    sim.advance(a)
                else:
                    raise RuntimeError("Unfinished diagnostic")
                stats["focal_games"]+=1
                stats["wins"]+=int(sim.game.winner==f)
        result[desc]=dict(stats)
    return {"seed":seed,"boards":boards,"rows":result}


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",required=True,type=Path)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    result=audit(a.pages,json.loads(a.report.read_text()),a.seed,a.boards)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
