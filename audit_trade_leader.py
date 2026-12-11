"""Separate blind game replay counts of actual leader-enabling trades."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json

from planning_counteroffer import possible_builds,change_in_finish
from planning_trade_defense import active_seat,payer_bundles
from planning_trade_leader import assessment,timing
from resource_tracker import change
from simulator import Action
from run import Simulation
from train_trade_leader import init,seats_for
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
        if s.game.actor!=focal or view.offer is None:
            s.advance(action)
            continue
        quote=next((Action(k) for k in ("accept","confirm") if Action(k) in view.actions),None)
        if quote:
            case=assessment(bot,view,quote)
            if case:
                decline,x=case
                tally["leader_quotes"]+=1
                if x[1]>=.25:
                    tally["likely_grants_build"]+=1
                    tally["likely_grants_build_declined"]+=int(action==decline)
            rival,give,take=payer_bundles(view.offer,focal)
            from simulator import covers
            hand=tuple(s.game.players[rival].cards)
            if s.game.score(rival,True)==9 and covers(hand,take) and change_in_finish(hand,change(hand,take,give),possible_builds(view,rival)):
                tally["actual_new_win_quotes"]+=1
                tally["actual_new_win_declined"]+=int(action.kind in ("reject","cancel","counter"))
                tally["actual_new_win_confirmed"]+=int(action.kind=="confirm")
                if timing(active_seat(view),focal,rival):
                    tally["actual_rival_moves_first"]+=1
                    tally["actual_rival_first_approved"]+=int(action.kind in ("accept","confirm"))
            if action.kind=="confirm" and sum(take)>sum(give):
                tally["premiums_confirmed"]+=1
        s.advance(action)
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=5879000)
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
