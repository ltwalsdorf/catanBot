"""Check hidden-hand calibration on matched actions; play a distinct win and trade audit."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import log
from pathlib import Path
import argparse,json

from planning_trade_belief import TradeBeliefTracker,read_config
from resource_tracker import ResourceTracker
from run import Simulation
from simulator import COSTS,covers
from train_trade_belief import init,seats_for
import validate_strong as standard


def overview(cfg,job):
    i,seed,focal,strict=job
    simulator=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    counts=Counter()
    for _ in range(20000):
        game=simulator.game
        if game.winner is not None:
            return counts+Counter(games=1,wins=int(game.winner==focal),end_vp=game.score(focal,True))
        bot,v=simulator.decision()
        a=bot.choose(v)
        if v.seat==focal and a.kind=="offer":
            counts[f"asks_{sum(a.args[2])}"]+=1
        if a.kind=="confirm" and v.offer and focal in (v.offer.maker,v.offer.target):
            give,take=(v.offer.give,v.offer.take) if focal==v.offer.maker else (v.offer.take,v.offer.give)
            counts["trades"]+=1
            counts["premiums_received"]+=int(sum(take)>sum(give))
            counts["premiums_paid"]+=int(sum(give)>sum(take))
        simulator.advance(a)
    raise RuntimeError("Unfinished behavior audit")


def accuracy(control,config,job):
    i,seed,focal,strict=job
    s=Simulation(seed,seats_for(control,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    refs=[ResourceTracker(focal),TradeBeliefTracker(focal,*read_config(config["trade_belief"]))]
    stats=[Counter(),Counter()]
    known=0
    for _ in range(20000):
        if s.game.winner is not None:
            return stats
        game=s.game
        start=len(game.events)
        bot,v=s.decision()
        a=bot.choose(v)
        s.advance(a)
        view,=game.resource_views(start,(focal,))
        for tracker in refs:
            tracker.update(view)
        true=tuple(tuple(p.cards) for p in game.players)
        assert all(tracker.joint_probability(true)>0 for tracker in refs),"True legal state excluded"
        if not view.events:
            continue
        if not any(e.kind in ("offer","counter","accept","discard","steal","turn") for e in view.events):
            continue
        if any(e.kind in ("offer","counter","accept") for e in view.events):
            known+=1
        for tracker,count in zip(refs,stats):
            count["states"]+=1
            count["joint_negative_log"]-=log(tracker.joint_probability(true))
            count["state_hypotheses"]+=len(tracker._weights)
            count["public_trade_states"]+=int(any(e.kind in ("offer","counter","accept") for e in view.events))
            for p in (1,2,3):
                p=(p+focal)%4
                pred=tracker.hand_probabilities(p)
                for kind in ("settlement","city","buy"):
                    target=COSTS[kind]
                    prob=sum(w for h,w in pred.items() if covers(h,target))
                    count["afford_observations"]+=1
                    count["afford_brier_sum"]+=(prob-int(covers(true[p],target)))**2
    raise RuntimeError("Unfinished calibration audit")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6679000)
    p.add_argument("--boards",type=int,default=36)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    control,candidate=r["incumbent_config"],r["candidate"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for mode,strict in (("ordinary",False),("conservative",True)):
            jobs=[(i,a.seed+i+500*strict,f,strict) for i in range(a.boards) for f in range(4)]
            result=out[mode]={"play":{},"calibration":{}}
            for n,c in (("incumbent",control),("candidate",candidate)):
                tally=Counter()
                for v in pool.map(partial(overview,c),jobs,chunksize=2):
                    tally.update(v)
                result["play"][n]=dict(tally)
            tallies=[Counter(),Counter()]
            for counters in pool.map(partial(accuracy,control,candidate),jobs,chunksize=2):
                for dest,src in zip(tallies,counters):
                    dest.update(src)
            for name,t in zip(("incumbent","candidate"),tallies):
                result["calibration"][name]={**dict(t),"mean_joint_negative_log":t["joint_negative_log"]/t["states"],
                                             "brier":t["afford_brier_sum"]/t["afford_observations"]}
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":main()
