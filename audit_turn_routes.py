"""Count actual same-turn builds in fresh, matched engine games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
from run import Simulation
from train_turn_routes import init,seats_for
from planning_turn_routes import routes
import validate_strong as standard


def evaluate(cfg,job):
    i,seed,focal,strict=job
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    tally=Counter()
    paths=[]
    tick=-1
    planned=None
    for _ in range(20000):
        if sim.game.winner is not None:
            tally.update(games=1,wins=int(sim.game.winner==focal))
            return tally
        bot,view=sim.decision()
        actor=sim.game.actor
        before=getattr(bot,"route",None)
        action=bot.choose(view)
        after=getattr(bot,"route",None)
        if actor==focal and view.phase=="main" and view.offer is None:
            if view.turn!=tick:
                tick=view.turn; paths=[]; planned=None
            options=routes(view)
            if options:
                tally["eligible_decisions"]+=1
                if view.scores[focal]==9:
                    tally["nine_point_decisions"]+=1
                for seq,_,_ in options:
                    if seq[0]==action:
                        paths.append((seq,1))
            if before is None and after is not None:
                planned=action.kind
                tally["planned_route"]+=1
                if view.scores[focal]==9:
                    tally["planned_at_nine"]+=1
            if action.kind in ("city","settlement"):
                tally[action.kind]+=1
                if before and action==before[1][0] and planned:
                    tally["completed_explicit_route"]+=1
                    tally[f"explicit_{planned}_to_{action.kind}"]+=1
                if any(j==len(seq)-1 and seq[j]==action for seq,j in paths):
                    tally["completed_a_legal_route"]+=1
                planned=None
            next_paths=[]
            for seq,j in paths:
                if j<len(seq)-1 and seq[j]==action:
                    next_paths.append((seq,j+1))
                elif j==1 and seq[0]==action:
                    next_paths.append((seq,j))
            paths=next_paths
        sim.advance(action)
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6079000)
    p.add_argument("--boards",type=int,default=36)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    control=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for label,strict in (("ordinary",False),("conservative",True)):
            for n,c in (("incumbent",control),("candidate",r["candidate"])):
                jobs=((i,a.seed+i+500*strict,focal,strict) for i in range(a.boards) for focal in range(4))
                stats=Counter()
                for x in pool.map(partial(evaluate,c),jobs,chunksize=2):
                    stats.update(x)
                out.setdefault(label,{})[n]=dict(sorted(stats.items()))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))

if __name__=="__main__":main()
