"""Audit exact counteroffer settlement and short-run construction."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from copy import deepcopy

from simulator import Action
from planning_winning_offer import WinningOfferBot
from planning_premium_reply import menu
from run import Simulation, simulate
from train_premium_reply import init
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


def direct_probe(sim,move,terminal=False):
    """Replay a live reply, count the exact settled exchange and short-run builds."""
    models={}
    for bot in sim.bots:
        model=getattr(getattr(bot,"bot",bot),"model",None)
        if model is not None:models[id(model)]=model
    shadow=deepcopy(sim,models)
    game=shadow.game
    p=game.actor
    terms=game.offer
    q=terms.maker
    if move.kind=="counter":
        terms=type(terms)(p,*move.args)
    turn=game.turn
    offset=len(game.events)
    direct=[]
    watching=True
    accepts=0
    def advance(a):
        nonlocal watching,accepts
        if watching and a.kind=="accept" and game.offer==terms:
            accepts+=1
        i=len(game.events)
        shadow.advance(a)
        if watching:
            direct.extend(e.data[0] for e in game.events[i:] if e.kind=="trade" and e.data[0]==terms)
            watching=game.offer==terms
    payable=(sum(terms.take) <= sum(game.players[q].cards) and
             all(x>=y for x,y in zip(game.players[q].cards,terms.take))) if move.kind=="counter" else True
    advance(move)
    for _ in range(300):
        if game.winner is not None or game.turn>=turn+4:
            break
        bot,v=shadow.decision()
        advance(bot.choose(v))
    else:
        raise RuntimeError("Unbounded premium reply probe")
    assert len(direct)<=1
    net=(sum(terms.take)-sum(terms.give))*(1 if p==terms.maker else -1) if direct else 0
    def count(s):
        return sum(e.kind=="build" and e.data[0]==s and e.data[1] in ("city","settlement")
                   for e in game.events[offset:])
    out=[len(direct),net,count(p),count(q),int(payable),accepts]
    if terminal:
        for _ in range(20000):
            if game.winner is not None:
                out.extend((int(game.winner==p),int(game.winner==q),game.winner))
                break
            bot,v=shadow.decision()
            shadow.advance(bot.choose(v))
        else:
            raise RuntimeError("Unfinished terminal reply probe")
    return out


def audited(seed,focal,strict,order,cfg):
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[order],strict),resource_observers=True)
    game=sim.game
    check=Counter()
    probes=[]
    for _ in range(20000):
        if game.winner is not None:
            c=sim.bots[focal]
            check.update(queries=c.reply_checks,adjusted=c.reply_changes)
            return game,check,probes
        bot,v=sim.decision()
        own=v.seat==focal
        pending=bot.cert_queue[0] if (own and bot.cert_queue and bot.cert_turn==v.turn and
                     bot.cert_queue[0] in v.actions and v.offer is None) else None
        ref=deepcopy(bot) if own and v.phase=="main" and v.offer is not None else None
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
            b=WinningOfferBot.choose(ref,v)
            check["matched"]+=1
            if a!=b:
                assert not pending and not bot.last_certificate and not bot.last_winning_quote
                assert v.phase=="main" and max(v.scores)<9
                assert b.kind=="accept" and a.kind=="counter"
                assert bot.last_reply[:2]==(b,a)
                o=v.offer
                assert a.args[0]==o.maker and a.args[1]==o.take
                assert sum(a.args[1])==1 and sum(a.args[2]) in (2,3)
                assert all(x>=y for x,y in zip(a.args[2],o.give))
                moves={"reference":b,"candidate":a,"reject":Action("reject")}
                for _,move,_ in menu(bot,v,b):
                    moves.setdefault(f"ask_{sum(move.args[2])}",move)
                readings={}
                for label,m in moves.items():
                    shadow=deepcopy(game)
                    shadow.validate(m); shadow.step(m); shadow.check_invariants()
                    check["verified_legal_forks"]+=1
                    readings[label]=direct_probe(sim,m,terminal=not probes)
                    check[f"probe_{label}_cases"]+=1
                    check[f"probe_{label}_terminal_cases"]+=int(not probes)
                    for field,value in zip(("direct","net","own_builds","rival_builds","payable","accepted","own_win","rival_win"),readings[label]):
                        check[f"probe_{label}_{field}"]+=value
                probes.append({"turn":v.turn,"score":v.scores[focal],"offer":[o.maker,o.target,o.give,o.take],
                               "premium":a.args,"forecast":bot.last_reply[2:],"branches":readings})
                check["changed"]+=1
                check[f"reprice_to_{sum(a.args[2])}"]+=1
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
    board_n=18
    start=16361000
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    assert cfg["parameters"]==control["parameters"]
    result=dict(board_starts=[start,start+500],boards_per_mode=board_n,
                branch_row_fields=["exact_confirmed","net_cards","own_point_builds","rival_point_builds",
                                   "actually_payable","exact_accepted","own_win","rival_win","winner"],
                branch_horizon_turn_numbers=4,terminal_scope="first adjustment in each paired game",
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
