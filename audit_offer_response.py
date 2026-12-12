"""Measure real offer conversion and premium trade counts independently."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse,json
from run import Simulation
from simulator import covers
from train_offer_response import init,seats_for
import validate_strong as standard


def evaluate(cfg,job):
    i,seed,focal,strict=job
    s=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    tally=Counter()
    for _ in range(20000):
        if s.game.winner is not None:
            tally.update(games=1,wins=int(s.game.winner==focal),end_vp=s.game.score(focal,True))
            return tally
        bot,v=s.decision();actor=s.game.actor;a=bot.choose(v)
        if actor==focal and a.kind=="offer":
            target,give,take=a.args
            if target is not None and sum(give)==1:
                count=sum(take)
                tally[f"asked_{count}"]+=1
                # True ability is only an audit measurement, never a policy feature.
                tally[f"could_pay_{count}"]+=int(covers(s.game.players[target].cards,take))
        if v.offer is not None:
            o=v.offer
            if o.maker==focal and a.kind=="accept" and sum(o.give)==1:
                tally[f"accepted_{sum(o.take)}"]+=1
            if a.kind=="confirm" and focal in (o.maker,o.target):
                give,take=(o.give,o.take) if focal==o.maker else (o.take,o.give)
                tally["closed_trade"]+=1
                tally["received_premium"]+=int(sum(take)>sum(give))
                tally["paid_premium"]+=int(sum(give)>sum(take))
        s.advance(a)
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6479000);p.add_argument("--boards",type=int,default=36)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=json.loads(a.report.read_text());control=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for label,strict in (("ordinary",False),("conservative",True)):
            for n,c in (("incumbent",control),("candidate",r["candidate"])):
                jobs=((i,a.seed+i+500*strict,focal,strict) for i in range(a.boards) for focal in range(4))
                stats=Counter()
                for x in pool.map(partial(evaluate,c),jobs,chunksize=2):stats.update(x)
                out.setdefault(label,{})[n]=dict(sorted(stats.items()))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))

if __name__=="__main__":main()
