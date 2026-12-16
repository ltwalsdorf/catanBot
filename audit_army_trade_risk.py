"""Evaluate the legal quote funding estimate against hidden labels on disjoint games."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from planning_army_trade_risk import BUY
from resource_tracker import change
from run import Simulation
from simulator import covers
from train_army_trade_risk import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=27553500
BOARDS=36


def job(spec):
    i,p,cfg=spec
    seed=SEED+i
    strict=(i//6+p)%2==1
    s=Simulation(seed,seats_for(cfg,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    rows=[]
    for _ in range(20000):
        g=s.game
        if g.winner is not None:return dict(seed=seed,seat=p,strict=strict,rows=rows)
        b,v=s.decision()
        eligible=v.seat==p and v.offer is not None and v.offer.target==p
        shadow=deepcopy(b) if eligible else None
        try:a=b.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                return dict(seed=seed,seat=p,strict=strict,censored=True)
            raise
        if eligible and a.kind=="accept":
            sh=shadow
            sh.army_trade_risk=(True,.40)
            alt=sh.choose(v)
            assert alt in v.actions
            if sh.army_risk_info:
                o=v.offer
                _,_,prob,credit,urgency,factor=sh.army_risk_info
                old=tuple(g.players[o.maker].cards) # label only
                assert covers(old,o.give)
                new=change(old,o.give,o.take)
                rows.append(dict(turn=v.turn,p=prob,credit=credit,urgency=urgency,factor=factor,
                    funded=not covers(old,BUY) and covers(new,BUY),
                    generic=prob*urgency-credit>=.40,army=alt!=a))
        s.advance(a)
    return dict(seed=seed,seat=p,strict=strict,censored=True)


def summarize(games):
    rows=[r for g in games for r in g.get("rows",[])]
    return dict(games=len(games),censored=sum(bool(g.get("censored")) for g in games),menus=len(rows),
        funded=sum(r["funded"] for r in rows),near_army=sum(r["factor"]>1 for r in rows),
        brier=sum((r["p"]-r["funded"])**2 for r in rows)/max(1,len(rows)),
        generic_reject=sum(r["generic"] for r in rows),army_reject=sum(r["army"] for r in rows),
        contrasts=sum(r["generic"]!=r["army"] for r in rows),
        generic_true_reject=sum(r["generic"] and r["funded"] for r in rows),
        army_true_reject=sum(r["army"] and r["funded"] for r in rows))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs");index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live);graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    cfg=candidates(champ)["weight-0.4-army"]
    cfg["army_trade_risk"]=None
    with ProcessPoolExecutor(2,initializer=initialize,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        games=list(pool.map(job,((i,p,cfg) for i in range(BOARDS) for p in range(4)),chunksize=2))
    audit=dict(seed=SEED,boards=BOARDS,all=summarize(games),rows=games,
               ordinary=summarize([g for g in games if not g["strict"]]),
               strict=summarize([g for g in games if g["strict"]]))
    print(audit["all"],flush=True)
    a.output.write_text(json.dumps(audit,sort_keys=True,separators=(",",":"))+"\n")


def initialize(root,live,graph):
    init(root,live,graph)
    from train_army_trade_risk import core
    base=core.policy
    def policy(seed,seat,cfg):
        if cfg.get("army_trade_risk",False) is not None:return base(seed,seat,cfg)
        bot=base(seed,seat,{**cfg,"army_trade_risk":{"army":True,"cut":.4}})
        bot.army_trade_risk=None
        return bot
    core.policy=policy


if __name__=="__main__":
    main()
