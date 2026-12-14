"""Measure exact same-menu pick edits during short, independently seeded setup traces."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from planning_split_draft import specialize
from planning_winning_offer import WinningOfferBot
from run import Simulation
from train_split_draft import init
import train_discard_horizon as core
import validate_strong as standard


def replay(arm, shared, job):
    seed, order, seat, mode = job
    rivals=standard.ORDERS[order] if mode!="mirror" else ("incumbent",)*3
    sim=Simulation(seed,core.seats_for(arm,seed,seat,rivals,mode=="strict"),resource_observers=True)
    rows=[]
    while sim.game.phase.startswith("setup"):
        bot,v=sim.decision()
        if v.seat==seat and v.phase=="setup_settlement":
            stage=len(rows); anchor=deepcopy(bot); pooled=deepcopy(bot)
            assert stage<2
            previous=anchor.rng.getstate()
            pooled.lookahead=specialize(pooled.lookahead, shared[stage])
            a=bot.choose(v)
            b=WinningOfferBot.choose(anchor,v)
            c=WinningOfferBot.choose(pooled,v)
            assert all(x in v.actions for x in (a,b,c))
            assert bot.rng.getstate()==anchor.rng.getstate()==pooled.rng.getstate()
            assert previous!=bot.rng.getstate()
            rows.append([a.args[0],b.args[0],c.args[0], len(v.actions)])
        else:
            a=bot.choose(v)
        sim.advance(a)
    assert len(rows)==2
    return [seed,order,seat,mode,rows]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    report=json.loads(args.report.read_bytes())
    cat={x["id"]:x for x in json.loads((args.pages/"bots.json").read_text())}
    c=report["incumbent_config"]
    graph=(args.pages/cat["graph-imitation"]["path"]).read_bytes()
    chosen=report["candidate"] or report["diagnostic_candidate"]
    shared=report["pooled_choice"]
    jobs=[(18308000+j*100+i,i%6,seat,mode) for j,mode in enumerate(("mixed","mirror"))
          for i in range(24) for seat in range(4)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init,
                             initargs=(str(args.pages/"runtime"),c,graph)) as pool:
        rows=list(pool.map(partial(replay,chosen,shared),jobs,chunksize=4))
    totals={}
    for mode in ("mixed","mirror"):
        out=[Counter(),Counter()]
        for _,_,_,label,picks in rows:
            if label!=mode:continue
            for counter,(a,b,c,s) in zip(out,picks):
                counter.update(menus=1,vs_anchor=int(a!=b),vs_shared=int(a!=c))
        totals[mode]=list(map(dict,out))
    args.output.write_text(json.dumps(dict(summary=totals,rows=rows),indent=2)+"\n")

if __name__=="__main__":
    main()
