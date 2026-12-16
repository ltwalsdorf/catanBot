"""Audit legal robber-resilient drafts and actual early blocked production."""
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
from train_robber_resilient_draft import init
from planning_liquidity_option import pay, production_claims
from planning_robber_resilient_draft import shocks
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


def actual_roll(game, focal, before_bank, held_before, tally):
    n=game.previous_roll
    if n==7:
        tally["sevens"]+=1
        return
    b=tuple(game.buildings)
    current=production_claims(game.board,b,game.robber,focal)[n-2]
    unblocked=production_claims(game.board,b,-1,focal)[n-2]
    got,_=pay(current,before_bank)
    otherwise,_=pay(unblocked,before_bank)
    assert tuple(after-old for after,old in zip(game.players[focal].cards,held_before))==got
    # An unblocked rival may exhaust common stock and stop our payout. Retain
    # the signed value, not merely a count of gross own tile pips.
    loss=sum(u-a for u,a in zip(otherwise,got))
    tally.update(early_rolls=1,actual_received=sum(got),unblocked_received=sum(otherwise),
                 net_blocked=loss)


def audited(seed, focal, strict, order, cfg, candidate):
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[order],strict),resource_observers=True)
    game=sim.game
    check=Counter()
    income=Counter(early_rolls=0,actual_received=0,unblocked_received=0,net_blocked=0,sevens=0)
    opening=[]
    probes=[]
    for _ in range(20000):
        if game.winner is not None:
            if candidate:
                c=sim.bots[focal]
                assert c.stress_changed==len(probes)
                check.update(queries=c.stress_queries,adjusted=c.stress_changed)
            assert len(opening)==2
            worst=max((z[-1] for z in shocks(game.board,*opening)),default=0.)
            all_actions={"winner":game.winner,"points":game.score(focal,True),"turn":game.turn,
                         "opening":opening,"worst_setup_loss":worst,**summary(game,focal),**income}
            return all_actions,check,probes
        bot,v=sim.decision()
        own=v.seat==focal
        probe=candidate and own and v.phase=="setup_settlement"
        pending=bot.cert_queue[0] if (candidate and own and bot.cert_queue and bot.cert_turn==v.turn and
                     bot.cert_queue[0] in v.actions and v.offer is None) else None
        ref=deepcopy(bot) if probe else None
        a=bot.choose(v)
        if pending:
            assert a==pending
            check["verified_suffix"]+=1
        if candidate and own and bot.last_certificate:
            shadow=deepcopy(game); rng=shadow.rng.getstate()
            for m in bot.last_certificate:
                assert shadow.actor==focal and shadow.active==focal and shadow.winner is None
                shadow.validate(m); shadow.step(m); shadow.check_invariants()
            assert shadow.winner==focal and rng==shadow.rng.getstate()
            check["verified_proofs"]+=1
        if candidate and own and bot.last_winning_quote:
            shadow=deepcopy(game)
            shadow.step(a)
            if Action("accept") in shadow.legal_actions():
                shadow.step(Action("accept")); shadow.step(Action("confirm"))
                rng=shadow.rng.getstate()
                for m in bot.last_winning_quote[1]:
                    shadow.validate(m); shadow.step(m); shadow.check_invariants()
                assert shadow.winner==focal and rng==shadow.rng.getstate()
                check["verified_after_legal_accept"]+=1
        if probe:
            ref.shadow_off=True
            b=WinningOfferBot.choose(ref,v)
            check["matched"]+=1
            if a!=b:
                assert not pending and not bot.last_certificate and not bot.last_winning_quote
                assert a.kind==b.kind=="settlement"
                assert bot.last_stress[:2]==(b,a)
                assert bot.last_stress[2]>0 and bot.last_stress[3]>0
                for m in (a,b):
                    shadow=deepcopy(game); shadow.validate(m); shadow.step(m); shadow.check_invariants()
                    check["verified_legal_forks"]+=1
                check["changed"]+=1
                check["changed_first" if not opening else "changed_second"]+=1
                probes.append({"pick":len(opening)+1,"reference":b.args[0],"candidate":a.args[0],
                               "proxy_gain":bot.last_stress[2],"proxy_risk_drop":bot.last_stress[3]})
        if own and v.phase=="setup_settlement":
            opening.append(a.args[0])
        track=a.kind=="roll" and game.turn<28
        if track:
            old_bank=tuple(game.bank); held=tuple(game.players[focal].cards)
        sim.advance(a)
        if track:
            actual_roll(game,focal,old_bank,held,income)
    raise ValueError("Unfinished audit")


def pair(cfg,control,job):
    i,seed,focal,strict=job
    order=i%6
    first,_,_=audited(seed,focal,strict,order,control,False)
    second,checks,probes=audited(seed,focal,strict,order,cfg,True)
    return {"seed":seed,"focal":focal,"strict":strict,"games":[first,second],"probes":probes},checks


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
    start=16061000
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
                    acc.update({k:v for k,v in g.items() if k not in ("winner","opening")})
                    acc["wins"]+=g["winner"]==focal
            result[key]={"checks":dict(tally),"outcome_flips":dict(flips),
                         "actual_actions":dict(zip(("incumbent","candidate"),map(dict,sums)))}
    assert sum(result[k]["checks"].get("queries",0) for k in ("mixed","strict"))>0
    a.output.write_text(json.dumps({"summary":result,"rows":details},indent=2)+"\n")


if __name__=="__main__":
    main()
