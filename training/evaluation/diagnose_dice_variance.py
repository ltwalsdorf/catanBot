"""Private exploratory paired-dice variance diagnostic; never a promotion test."""
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from random import Random
from statistics import correlation, stdev
import argparse
import json

from planning_cards import policy
from train_synergy import init
from train_planning_v2 import paired, save
from run import Simulation
import validate_strong as standard


CONTROL=CANDIDATE=None


def setup(runtime,incumbent,candidate,graph):
    global CONTROL,CANDIDATE
    CONTROL,CANDIDATE=incumbent,candidate
    init(runtime,incumbent,graph)


def dice(seed):
    rng=Random(seed)
    while True:
        yield rng.randint(1,6)+rng.randint(1,6)


def game(seed,seat,order,config,use_tape):
    others=iter(standard.ORDERS[order])
    bots=[policy(seed*4+p,p,config) if p==seat else standard.bot(next(others),seed,p) for p in range(4)]
    sim=Simulation(seed,bots,resource_observers=True)
    if use_tape:
        sim.game.dice=dice((seed*4+seat)^0xA90FE9)
    initial=(sim.game.board,tuple(sim.game.deck))
    for _ in range(20000):
        bot,view=sim.decision();sim.advance(bot.choose(view))
        if sim.game.winner is not None:
            break
    assert sim.game.winner is not None
    rolls=[e.data[1] for e in sim.game.events if e.kind=="roll"]
    steals=sum(e.kind=="steal" for e in sim.game.events)
    return int(sim.game.winner==seat),rolls,steals,tuple(sim.actions),initial


def benchmark(task):
    seed,order=task
    states=[]
    normal_changes=tape_changes=0
    for tape in (False,True):
        counts=[0,0]
        for seat in range(4):
            candidate=game(seed,seat,order,CANDIDATE,tape)
            anchor=game(seed,seat,order,CONTROL,tape)
            if order==0 and seat==0:
                assert anchor==game(seed,seat,order,CONTROL,tape)
            assert anchor[4]==candidate[4]
            n=min(len(candidate[1]),len(anchor[1]))
            if tape:
                stream=list(islice(dice((seed*4+seat)^0xA90FE9),n))
                assert candidate[1][:n]==anchor[1][:n]==stream
                tape_changes+=candidate[2]!=anchor[2]
            else:
                normal_changes+=candidate[1][:n]!=anchor[1][:n]
            counts[0]+=candidate[0];counts[1]+=anchor[0]
        states.append(counts)
    return seed,*states,normal_changes,tape_changes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    cat={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    control=json.loads((a.pages/cat["planning-outcome-01"]["path"]).read_text())
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    source=Path(__file__).resolve().parents[2]/"experiments"/"challengers/005/challenger-05-cards.json"
    candidate=json.loads(source.read_text())["candidate"]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=setup,initargs=(str(a.pages/"runtime"),control,candidate,graph)) as pool:
        rows=list(pool.map(benchmark,[(2611000+i,i%6) for i in range(96)],chunksize=2))
    report={"diagnostic_only":True,"candidate":"archived Challenger 05","control":"Outcome Planning 01",
            "opponents":["Outcome Planning 01","Graph imitation","Frozen planning"],"rows":rows,
            "normal_roll_prefix_divergences":sum(r[3] for r in rows),"tape_games_with_different_steal_counts":sum(r[4] for r in rows)}
    for name,ix in (("ordinary",1),("dice_tape",2)):
        x=[[r[0],r[ix][0],4] for r in rows]; y=[[r[0],r[ix][1],4] for r in rows]
        report[name]={"paired":paired(x,y),"paired_sd":stdev((c[1]-b[1])/4 for c,b in zip(x,y)),
                      "board_correlation":correlation([c[1] for c in x],[b[1] for b in y])}
    save(a.output,report)
    print({k:v for k,v in report.items() if k!="rows"})


if __name__=="__main__":
    main()
