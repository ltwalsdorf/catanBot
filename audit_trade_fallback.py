"""Count exact opening and counter outcomes on disjoint diagnostic boards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from collections import Counter
from run import Simulation
from train_trade_fallback import init,seats_for
from validate_strong import ORDERS


def one(job):
    variant, cfg, seed, order, stress = job
    stats=Counter()
    for focal in range(4):
        sim=Simulation(seed,seats_for(cfg,seed,focal,ORDERS[order],stress),resource_observers=True)
        for _ in range(20000):
            if sim.game.winner is not None:break
            actor=sim.game.actor
            bot,view=sim.decision()
            offer=sim.game.offer
            a=bot.choose(view)
            if actor==focal and a.kind in ("offer","counter") and sum(a.args[1])==1:
                target,_,take=a.args
                count=sum(take)
                stats[f"{a.kind}_asked_{count}"]+=1
                if a.kind=="offer" and count==1 and hasattr(bot,"premium_resistance") and bot.fallback.threshold:
                    if bot.premium_resistance[target]>=bot.fallback.threshold:
                        stats["balanced_offer_to_resistant_target"]+=1
            if a.kind=="confirm" and offer and offer.maker==focal and sum(offer.give)==1:
                stats[f"closed_asked_{sum(offer.take)}"]+=1
            sim.advance(a)
        if sim.game.winner is None:raise RuntimeError("Unfinished diagnostic game")
        stats["games"]+=1
        stats["focal_wins"]+=int(sim.game.winner==focal)
    return ("conservative" if stress else "ordinary",variant,dict(stats))


def main():
    p=argparse.ArgumentParser()
    for k in ("pages","report","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    base=report['incumbent_config']
    roster={v["id"]:v for v in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    models={"candidate":report["candidate"],"incumbent":base}
    total={p:{q:Counter() for q in models} for p in ("ordinary","conservative")}
    ordinary,conservative=5311100,5317100
    jobs=((name,cfg,seed+i,i%6,flag) for seed,flag in ((ordinary,False),(conservative,True))
          for i in range(36) for name,cfg in models.items())
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),base,graph)) as pool:
        for panel,model,values in pool.map(one,jobs,chunksize=2):
            total[panel][model].update(values)
    output={"ordinary_panel_start":ordinary,"conservative_panel_start":conservative,
            "boards_per_panel":36,"diagnostic_only":True,"counts":total}
    a.output.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output))

if __name__=="__main__":main()
