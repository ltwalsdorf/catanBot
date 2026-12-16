"""Audit actual action choices on a separate blind seed panel."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse,json
from run import Simulation
from train_action_value import init,seats_for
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
        if actor==focal and v.phase=="main" and v.offer is None:
            stage="early" if v.turn<40 else "mid" if v.turn<75 else "late"
            tally[f"{stage}_{a.kind}"]+=1
        if a.kind=="confirm" and v.offer is not None:
            o=v.offer
            if focal in (o.maker,o.target):
                give,take=(o.give,o.take) if focal==o.maker else (o.take,o.give)
                tally["closed_trade"]+=1
                tally["received_premium"]+=int(sum(take)>sum(give))
                tally["paid_premium"]+=int(sum(give)>sum(take))
        s.advance(a)
    raise RuntimeError("Unfinished audit game")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6379000);p.add_argument("--boards",type=int,default=36)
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
