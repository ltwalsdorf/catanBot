"""Audit protected insurance decisions and realized discard costs."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from copy import deepcopy

from simulator import Action
from planning_winning_offer import WinningOfferBot
from run import Simulation
from train_project_insurance import init
from planning_project_insurance import KINDS, spend
from weighted_bot import build_objectives, hand_progress
from simulator import COSTS, covers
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


def audited(seed, focal, strict, order, cfg, candidate):
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[order],strict),resource_observers=True)
    game=sim.game
    check=Counter()
    income=Counter(discard_events=0,discarded_cards=0,discarded_project_value=0.,bought_at_risk=0,city_or_settlement_after_insurance=0)
    pending_turn=-1
    probes=[]
    for _ in range(20000):
        if game.winner is not None:
            if candidate:
                c=sim.bots[focal]
                assert c.insurance_changes==len(probes)
                check.update(queries=c.insurance_queries,adjusted=c.insurance_changes)
            all_actions={"winner":game.winner,"points":game.score(focal,True),"turn":game.turn,
                         **summary(game,focal),**income}
            return all_actions,check,probes
        bot,v=sim.decision()
        own=v.seat==focal
        probe=candidate and own and v.phase=="main" and v.offer is None and 7<=sum(v.hand)<=15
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
                assert a.kind in KINDS and b.kind in KINDS
                assert bot.last_insurance[:2]==(b,a)
                assert bot.last_insurance[2]>0 and bot.last_insurance[3]>.025
                assert not any(x.kind in ("city","settlement") for x in v.actions)
                h0,_=spend(v,b); h1,_=spend(v,a)
                goals=tuple((k,w) for k,w in build_objectives(v) if k in ("city","settlement") and w>=4)
                assert not any(covers(h0,COSTS[k]) and not covers(h1,COSTS[k]) for k,_ in goals)
                for m in (a,b):
                    shadow=deepcopy(game); shadow.validate(m); shadow.step(m); shadow.check_invariants()
                    after=tuple(shadow.players[focal].cards)
                    assert after==spend(v,m)[0]
                    check["verified_legal_forks"]+=1
                check["changed"]+=1
                check[f"change_{b.kind}_to_{a.kind}"]+=1
                probes.append({"turn":v.turn,"reference":[b.kind,b.args],"candidate":[a.kind,a.args],
                               "hand":v.hand,"reference_after":h0,"candidate_after":h1,
                               "proxy_gain":bot.last_insurance[2],"proxy_risk_drop":bot.last_insurance[3]})
                pending_turn=v.turn
        if own and a.kind=="discard":
            goals=tuple((k,w) for k,w in build_objectives(v) if k in ("city","settlement") and w>=4)
            left=tuple(h-d for h,d in zip(v.hand,a.args))
            loss=hand_progress(v.hand,goals)-hand_progress(left,goals) if goals else 0.
            income.update(discard_events=1,discarded_cards=sum(a.args),discarded_project_value=loss)
        if own and a.kind=="buy" and sum(v.hand)>7:
            income["bought_at_risk"]+=1
        if own and a.kind in ("city","settlement") and v.phase=="main" and pending_turn==v.turn:
            income["city_or_settlement_after_insurance"]+=1
        sim.advance(a)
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
    start=16161000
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
                    acc.update({k:v for k,v in g.items() if k!="winner"})
                    acc["wins"]+=g["winner"]==focal
            result[key]={"checks":dict(tally),"outcome_flips":dict(flips),
                         "actual_actions":dict(zip(("incumbent","candidate"),map(dict,sums)))}
    assert sum(result[k]["checks"].get("queries",0) for k in ("mixed","strict"))>0
    a.output.write_text(json.dumps({"summary":result,"rows":details},indent=2)+"\n")


if __name__=="__main__":
    main()
