"""Measure real decision exposure, blocked production, and wins in matched branch games."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
from pathlib import Path

from board import TILES
from planning_winning_offer import WinningOfferBot
from planning_visible_lead import BUY, pressure
from run import Simulation, simulate
from train_visible_lead import init
from train_discard_horizon import seats_for
import validate_strong as standard


def direct_probe(sim,move,focal):
    models={}
    for b in sim.bots:
        m=getattr(getattr(b,"bot",b),"model",None)
        if m is not None:models[id(m)]=m
    shadow=deepcopy(sim,models)
    g=shadow.game
    shadow.bots[focal].reveal=("public",0.,0.)
    assert g.actor==focal and g.active==focal
    start=g.turn
    block=stolen=gross=point=public=0
    trace=[]
    def advance(a):
        nonlocal block,stolen,gross,point,public
        is_near=g.turn<start+4
        seat=g.actor
        offset=len(g.events)
        if is_near and a.kind=="roll" and g.board.numbers[g.robber]:
            occupied=sum(b[1] for i in TILES[g.robber] if (b:=g.buildings[i]) and b[0]==focal)
        else:
            occupied=0
        shadow.advance(a)
        events=g.events[offset:]
        if not is_near:return
        for e in events:
            if (e.kind=="robber" and seat!=focal and
                any((b:=g.buildings[i]) and b[0]==focal for i in TILES[e.data[1]])):
                block+=1
            if e.kind=="roll" and e.data[1]==g.board.numbers[g.robber]:
                gross+=occupied
            if e.kind=="steal" and e.data[1]==focal:
                stolen+=1
            if e.kind=="draw" and e.data[0]==focal:
                trace.append(e.data[1])
                point+=e.data[1]=="point"
            if e.kind=="build" and e.data[0]==focal and e.data[1] in ("settlement","city"):
                public+=1
    g.validate(move)
    advance(move)
    snapshot=None
    for _ in range(20000):
        if snapshot is None and (g.turn>=start+4 or g.winner is not None):
            snapshot=[block,stolen,gross,point,public,len(trace),g.score(focal,True)]
        if g.winner is not None:
            return snapshot+[g.winner,int(g.winner==focal),trace]
        b,v=shadow.decision();advance(b.choose(v))
    raise ValueError("Unfinished exact lead branch")


def audited(seed,focal,strict,order,cfg):
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[order],strict),resource_observers=True)
    game=sim.game
    counts=Counter()
    probes=[]
    opportunities=[]
    for _ in range(20000):
        if game.winner is not None:
            c=sim.bots[focal]
            counts.update(queries=c.role_checks,adjusted=c.role_changes)
            return game,counts,opportunities,probes
        bot,v=sim.decision()
        own=v.seat==focal
        pending=bot.cert_queue[0] if (own and bot.cert_queue and bot.cert_turn==v.turn and
                     bot.cert_queue[0] in v.actions and v.offer is None) else None
        prev=bot.role_checks if own else 0
        mark=own and v.phase=="main" and v.offer is None and BUY in v.actions
        reference=deepcopy(bot) if mark else None
        a=bot.choose(v)
        if pending:
            assert a==pending
            counts["verified_suffix"]+=1
        if own and bot.last_certificate:
            shadow=deepcopy(game); rng=shadow.rng.getstate()
            for m in bot.last_certificate:
                assert shadow.actor==focal and shadow.active==focal and shadow.winner is None
                shadow.validate(m); shadow.step(m); shadow.check_invariants()
            assert shadow.winner==focal and rng==shadow.rng.getstate()
            counts["verified_proofs"]+=1
        if own and bot.last_winning_quote:
            shadow=deepcopy(game)
            shadow.step(a)
            from simulator import Action
            if Action("accept") in shadow.legal_actions():
                shadow.step(Action("accept")); shadow.step(Action("confirm"))
                rng=shadow.rng.getstate()
                for m in bot.last_winning_quote[1]:
                    shadow.validate(m); shadow.step(m); shadow.check_invariants()
                assert shadow.winner==focal and rng==shadow.rng.getstate()
                counts["verified_after_legal_accept"]+=1
        if reference is not None:
            b=WinningOfferBot.choose(reference,v)
            counts["matched"]+=1
            if bot.role_checks!=prev:
                x=pressure(v,b,bool(pending) or reference.last_certificate or reference.last_winning_quote)
                assert x==bot.markers[-1] and a in (BUY,b) and b.kind in ("city","settlement")
                opportunities.append([v.turn,v.scores[focal],b.kind,x,int(a!=b)])
                # Counterfactual for every actual change, plus first unswitched
                # opportunity per game. All use the same pre-action world and
                # deck; downstream focal decisions use the unchanged policy.
                if a!=b or counts["unselected_probes"]==0:
                    if a==b:counts["unselected_probes"]+=1
                    else:
                        assert bot.last_role==(b,BUY,x)
                        counts["changed"]+=1
                    if cfg["visible_lead"]["mode"]=="state":
                        probes.append({"turn":v.turn,"build":[b.kind,b.args],"exposure":x,
                                       "switched":a!=b,
                                       "public":direct_probe(sim,b,focal),"hidden":direct_probe(sim,BUY,focal)})
                        counts["legal_forks"]+=2
            else:
                assert a==b
        sim.advance(a)
    raise ValueError("Unfinished role audit")


def pair(control,variants,job):
    i,seed,focal,strict=job
    order=i%6
    games={}
    incumbent,_=simulate(seed,bots=seats_for(control,seed,focal,standard.ORDERS[order],strict),
                         resource_observers=True)
    assert incumbent.winner is not None
    games["incumbent"]={"winner":incumbent.winner,"points":incumbent.score(focal,True),"turn":incumbent.turn}
    tally={}
    for k,cfg in variants.items():
        if k=="state":
            g,counts,opportunities,probes=audited(seed,focal,strict,order,cfg)
        else:
            bots=seats_for(cfg,seed,focal,standard.ORDERS[order],strict)
            g,_=simulate(seed,bots=bots,resource_observers=True)
            b=bots[focal]
            counts=Counter(queries=b.role_checks,adjusted=b.role_changes)
            opportunities=b.markers
            probes=[]
        assert g.winner is not None
        tally[k]=counts
        games[k]={"winner":g.winner,"points":g.score(focal,True),"turn":g.turn,
                  "opportunities":opportunities,"probes":probes}
    return {"seed":seed,"focal":focal,"strict":strict,"games":games},tally


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    control=r["incumbent_config"]
    variants=r["fit_configs"]
    board_n=18
    start=16561000
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    report=dict(board_starts=[start,start+500],boards_per_mode=board_n,
                fields=["rival_blocks","stolen_cards","gross_blocked_roll_units","hidden_points_drawn",
                        "points_built","development_bought","true_points_at_next_turn",
                        "winner","focal_win","private_simulated_draws"],
                horizon="from choice through next three rival turns, then terminal replay",
                no_lookahead="Bot features use visible scores and deck/hand counts only; draw contents are audit-only.")
    details={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for key,strict in (("mixed",False),("strict",True)):
            jobs=[(i,start+500*strict+i,j,strict) for i in range(board_n) for j in range(4)]
            detail=[]
            sums={k:Counter() for k in ("incumbent",*variants)}
            pairs={}
            for row,tally in pool.map(partial(pair,control,variants),jobs,chunksize=2):
                detail.append(row)
                focal=row["focal"]
                for k,g in row["games"].items():
                    sums[k].update(wins=g["winner"]==focal,points=g["points"],turns=g["turn"])
                    sums[k].update(tally.get(k,{}))
                for item in row["games"]["state"]["probes"]:
                    mark="switched" if item["switched"] else "unswitched"
                    sums_nc=pairs.setdefault(mark,{"public":Counter(),"hidden":Counter()})
                    for k,x in sums_nc.items():
                        x["cases"]+=1
                        for field,value in zip(report["fields"],item[k]):
                            if field not in ("winner","private_simulated_draws"):x[field]+=value
            report[key]=dict(armpolicies=sums,paired_choices=pairs)
            details[key]=detail
    assert sum(report[k]["armpolicies"]["state"]["queries"] for k in details)>0
    a.output.write_text(json.dumps(dict(summary=report,rows=details),indent=2)+"\n")


if __name__=="__main__":
    main()
