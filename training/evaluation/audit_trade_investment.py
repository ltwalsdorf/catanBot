"""Count actual net-card payments and premium earnings in exact game traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from collections import Counter
from run import Simulation
from train_trade_investment import init,seats_for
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
            offer=view.offer
            a=bot.choose(view)
            if actor==focal and offer and any(x.kind in ("accept","confirm") for x in view.actions):
                from planning_trade_defense import payer_bundles
                _,give,take=payer_bundles(offer,focal)
                if sum(give)>sum(take):
                    stats["legal_net_payment_decisions"]+=1
                    stats["payment_"+a.kind]+=1
            if a.kind=="confirm" and offer and focal in (offer.target,offer.maker):
                from planning_trade_defense import payer_bundles
                _,give,take=payer_bundles(offer,focal)
                edge=sum(take)-sum(give)
                stats["closed_net_cards_earned" if edge>0 else "closed_net_cards_paid" if edge<0 else "closed_even"]+=1
                stats["net_cards_paid"]+=max(0,-edge)
                stats["net_cards_earned"]+=max(0,edge)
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
    ordinary,conservative=5711100,5717100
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
