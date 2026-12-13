"""Confirm legal lines and measure executed, not offered, trades on fresh boards."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from copy import deepcopy

from simulator import Action
from planning_winning_offer import WinningOfferBot
from run import Simulation, simulate
from train_tender_option import init
from train_discard_horizon import seats_for
import validate_strong as standard


def summary(game, focal):
    c=Counter(confirmed=0,confirmed_as_maker=0,cards_given=0,cards_received=0,
              positive=0,equal=0,negative=0,bank=0,buys=0,roads=0,cities=0,settlements=0)
    for e in game.events:
        if e.kind=="trade":
            o,=e.data
            if focal not in (o.maker,o.target):
                continue
            maker=o.maker==focal
            give,take=(sum(o.give),sum(o.take)) if maker else (sum(o.take),sum(o.give))
            c.update(confirmed=1,confirmed_as_maker=int(maker),cards_given=give,cards_received=take)
            c["positive" if take>give else "negative" if give>take else "equal"]+=1
        elif e.kind=="bank_trade" and e.data[0]==focal:
            c["bank"]+=1
        elif e.kind=="buy" and e.data[0]==focal:
            c["buys"]+=1
        elif e.kind=="build" and e.data[0]==focal:
            c[{"road":"roads","city":"cities","settlement":"settlements"}[e.data[1]]]+=1
    c["net_cards"]=c["cards_received"]-c["cards_given"]
    return dict(c)


def direct_probe(sim,move):
    """Resolve precisely this quote on a matched fork, then continue the own turn."""
    models={}
    for bot in sim.bots:
        model=getattr(getattr(bot,"bot",bot),"model",None)
        if model is not None:models[id(model)]=model
    shadow=deepcopy(sim,models)
    game=shadow.game
    p=game.actor
    target,give,take=move.args
    turn=game.turn
    offset=len(game.events)
    shadow.advance(move)
    direct=False
    for _ in range(150):
        if game.winner is not None or game.turn!=turn:
            break
        bot,v=shadow.decision()
        act=bot.choose(v)
        old=game.offer
        shadow.advance(act)
        if act.kind=="confirm" and old and (old.maker,old.target,old.give,old.take)==(p,target,give,take):
            direct=True
        if not direct and game.offer is None:
            break
    else:
        raise RuntimeError("Unbounded tender probe")
    builds=sum(e.kind=="build" and e.data[0]==p and e.data[1] in ("city","settlement")
               for e in game.events[offset:])
    buys=sum(e.kind=="buy" and e.data[0]==p for e in game.events[offset:])
    return [int(direct),sum(take)-sum(give) if direct else 0,builds if direct else 0,buys if direct else 0]


def audited(seed,focal,strict,order,cfg):
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[order],strict),resource_observers=True)
    game=sim.game
    check=Counter()
    probes=[]
    for _ in range(20000):
        if game.winner is not None:
            c=sim.bots[focal]
            check.update(queries=c.tender_queries,adjusted=c.tender_adjusted)
            return game,check,probes
        bot,v=sim.decision()
        own=v.seat==focal
        pending=bot.cert_queue[0] if (own and bot.cert_queue and bot.cert_turn==v.turn and
                     bot.cert_queue[0] in v.actions and v.offer is None) else None
        ref=deepcopy(bot) if own and v.phase=="main" and v.offer is None else None
        a=bot.choose(v)
        if pending:
            assert a==pending
            check["verified_suffix"]+=1
        if own and bot.last_certificate:
            shadow=deepcopy(game); rng=shadow.rng.getstate()
            for m in bot.last_certificate:
                assert shadow.actor==focal and shadow.active==focal and shadow.winner is None
                shadow.validate(m); shadow.step(m); shadow.check_invariants()
            assert shadow.winner==focal and rng==shadow.rng.getstate()
            check["verified_proofs"]+=1
        if own and bot.last_winning_quote:
            shadow=deepcopy(game)
            shadow.step(a)
            if Action("accept") in shadow.legal_actions():
                shadow.step(Action("accept")); shadow.step(Action("confirm"))
                rng=shadow.rng.getstate()
                for m in bot.last_winning_quote[1]:
                    shadow.validate(m); shadow.step(m); shadow.check_invariants()
                assert shadow.winner==focal and rng==shadow.rng.getstate()
                check["verified_after_legal_accept"]+=1
        if ref is not None:
            ref.shadow_off=True
            b=WinningOfferBot.choose(ref,v)
            check["matched"]+=1
            if a!=b:
                assert not pending and not bot.last_certificate and not bot.last_winning_quote
                assert v.phase=="main" and v.scores[v.seat]<8 and max(v.scores)<9
                assert a.kind==b.kind=="offer"
                qa,ga,ta=a.args;qb,gb,tb=b.args
                assert qa==qb and ta==tb and sum(ga)==sum(gb)==1 and ga!=gb
                assert bot.last_tender[:2]==(b,a)
                old=direct_probe(sim,b);new=direct_probe(sim,a)
                for label,m in (("reference",old),("candidate",new)):
                    for label2,value in zip(("direct","net","point_builds","buys"),m):
                        check[f"probe_{label}_{label2}"]+=value
                probes.append({"turn":v.turn,"score":v.scores[focal],"target":qa,"take":ta,
                               "reference_payment":gb,"candidate_payment":ga,"reference":old,"candidate":new})
                check["changed"]+=1
                check[f"change_{b.kind}_to_{a.kind}"]+=1
                for m in (a,b):
                    shadow=deepcopy(game)
                    shadow.validate(m); shadow.step(m); shadow.check_invariants()
                    check["verified_legal_forks"]+=1
        sim.advance(a)
    raise ValueError("Unfinished audit")


def pair(cfg,control,job):
    i,seed,focal,strict=job
    order=i%6
    candidate,checks,probes=audited(seed,focal,strict,order,cfg)
    incumbent,_=simulate(seed,bots=seats_for(control,seed,focal,standard.ORDERS[order],strict),
                         resource_observers=True)
    assert incumbent.winner is not None
    games=[{"winner":g.winner,"points":g.score(focal,True),"turn":g.turn,**summary(g,focal)}
           for g in (incumbent,candidate)]
    return {"seed":seed,"focal":focal,"strict":strict,"games":games,"probes":probes},checks


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    control=r["incumbent_config"]
    cfg=r["candidate"] or r["diagnostic_candidate"]
    board_n=21
    start=15961000
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    assert cfg["parameters"]==control["parameters"]
    result=dict(board_starts=[start,start+500],boards_per_mode=board_n,
                label=r["selected"] or r["diagnostic_label"],diagnostic_only=r["decision"]!="promote")
    details={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for key,strict in (("mixed",False),("strict",True)):
            jobs=[(i,start+500*strict+i,j,strict) for i in range(board_n) for j in range(4)]
            tally=Counter()
            flips=Counter()
            sums=[Counter(),Counter()]
            details[key]=[]
            for row,checked in pool.map(partial(pair,cfg,control),jobs,chunksize=2):
                details[key].append(row); tally.update(checked)
                focal=row["focal"]
                x,y=(g["winner"] for g in row["games"])
                flips["same_winner" if x==y else "focal_gain" if y==focal else
                      "focal_loss" if x==focal else "rival_only_swap"]+=1
                for acc,g in zip(sums,row["games"]):
                    acc.update({k:v for k,v in g.items() if k not in ("winner",)})
                    acc["wins"]+=g["winner"]==focal
            result[key]={"checks":dict(tally),"outcome_flips":dict(flips),
                         "actual_actions":dict(zip(("incumbent","candidate"),map(dict,sums)))}
    assert sum(result[k]["checks"].get("queries",0) for k in ("mixed","strict"))>0
    a.output.write_text(json.dumps({"summary":result,"rows":details},indent=2)+"\n")


if __name__=="__main__":
    main()
