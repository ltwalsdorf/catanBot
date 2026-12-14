"""Audit exact new offer arguments, conditional legal chains, and actual completion."""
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
from train_port_bridge import init, ARMS
from planning_port_bridge import bridge_terms, quotes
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


def direct_probe(sim,move,p,request,bank,goal,terminal=False):
    models={}
    for bot in sim.bots:
        x=getattr(getattr(bot,"bot",bot),"model",None)
        if x is not None:models[id(x)]=x
    branch=deepcopy(sim,models)
    game=branch.game
    start=game.turn
    offset=len(game.events)
    if move.kind=="end":
        branch.bots[p].bridge_off=True
    offer_events=[]
    def advance(a):
        before=len(game.events)
        stamp=game.turn
        branch.advance(a)
        if stamp==start:
            offer_events.extend(game.events[before:])
    advance(move)
    for _ in range(500):
        if game.winner is not None or game.turn>=start+4:break
        bot,v=branch.decision();advance(bot.choose(v))
    else:raise RuntimeError("Unbounded bridge probe")
    stage=0
    for e in offer_events:
        if (e.kind=="trade" and e.data[0].maker==p and
                (e.data[0].target,e.data[0].give,e.data[0].take)==request.args):
            stage=max(stage,1)
        if stage==1 and e.kind=="bank_trade":
            seat,give,take=e.data
            i,j=bank.args
            if seat==p and give[i]>0 and take[j]==1:stage=2
        if stage==2 and e.kind=="build" and e.data[:3]==(p,goal.kind,goal.args[0]):
            stage=3
    points=sum(e.kind=="build" and e.data[0]==p and e.data[1] in ("city","settlement")
               for e in game.events[offset:])
    port_net=sum(request.args[2])-sum(request.args[1]) if stage else 0
    out=[int(stage>=1),int(stage>=2),int(stage>=3),points,port_net]
    if terminal:
        for _ in range(20000):
            if game.winner is not None:
                out.append(int(game.winner==p))
                break
            bot,v=branch.decision();branch.advance(bot.choose(v))
        else:raise RuntimeError("Unfinished terminal bridge fork")
    return out


def audited(seed,focal,strict,order,cfg):
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[order],strict),resource_observers=True)
    game=sim.game
    check=Counter()
    probes=[]
    for _ in range(20000):
        if game.winner is not None:
            c=sim.bots[focal]
            check.update(queries=c.bridge_checks,adjusted=c.bridge_changes)
            return game,check,probes
        bot,v=sim.decision()
        own=v.seat==focal
        pending=bot.cert_queue[0] if (own and bot.cert_queue and bot.cert_turn==v.turn and
                     bot.cert_queue[0] in v.actions and v.offer is None) else None
        audit=own and v.phase=="main" and v.offer is None and Action("offer") in v.actions
        ref=deepcopy(bot) if audit else None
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
        if audit:
            ref.bridge_off=True
            previous_offer=ref.last_offer
            b=ref.choose(v)
            check["exact_champion_decisions"]+=1
            check["concrete_champion_menu_actions"]+=len(ref.seen_quotes)
            assert ref.seen_quotes==bot.seen_quotes
            if (b.kind=="end" and previous_offer!=v.turn and v.turn>=8 and
                v.scores[focal]<8 and max(v.scores)<9 and not ref.last_certificate and
                not ref.last_winning_quote):
                stem=bridge_terms(v,4,True)
                if stem and stem[1]:
                    check["source_states_with_port_chain"]+=1
                    counts={k:0 for k in ARMS}
                    for k,profile in ARMS.items():
                        ref.bridge=profile
                        novel=quotes(ref,v,ref.seen_quotes)
                        counts[k]=len(novel)
                        check[k+"_states_with_credible_quote"]+=bool(novel)
                        check[k+"_credible_quotes"]+=len(novel)
                    check["structural_suffixes"]+=len(stem[1])
            if bot.last_bridge and bot.last_bridge[0]=="offer":
                assert b.kind=="end" and a.kind=="offer"
                _,new,bank,goal,forecast=bot.last_bridge
                assert new==a and new not in ref.seen_quotes and new not in v.actions
                assert Action("offer") in v.actions and bank not in v.actions and goal not in v.actions
                source=deepcopy(game)
                source.validate(new); source.step(new); source.check_invariants()
                check["novel_argument_tuple"]+=1
                payable=Action("accept") in source.legal_actions()
                if payable:
                    source.step(Action("accept")); source.step(Action("confirm"))
                    for m in (bank,goal):
                        source.validate(m); source.step(m); source.check_invariants()
                    assert game.rng.getstate()==source.rng.getstate()
                    check["proved_payable_chain"]+=1
                results={"reference":direct_probe(sim,b,focal,new,bank,goal,terminal=not probes),
                         "candidate":direct_probe(sim,new,focal,new,bank,goal,terminal=not probes)}
                for label,w in results.items():
                    check[f"{label}_cases"]+=1
                    check[f"{label}_terminal_cases"]+=len(w)==6
                    for field,n in zip(("exact_confirm","exact_port","exact_build","points","net_cards","wins"),w):
                        check[f"{label}_{field}"]+=n
                menu=[[x.kind,x.args] for x in sorted(ref.seen_quotes,key=repr)]
                probes.append({"turn":v.turn,"score":v.scores[focal],"legal_kinds":sorted({x.kind for x in v.actions}),
                               "actual_champion_quotes":menu,"champion_selected":b.kind,
                               "generated_offer":new.args,"port":bank.args,"point":[goal.kind,goal.args],
                               "payable":payable,"forecast":forecast,**results})
            elif own and bot.last_bridge:
                assert bot.last_bridge[0] in ("bank","build")
                check["actual_"+bot.last_bridge[0]]+=1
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
    start=16761000
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    assert cfg["parameters"]==control["parameters"]
    result=dict(board_starts=[start,start+500],boards_per_mode=board_n,
                fields=["exact_confirm","exact_port","exact_build","points","confirmed_net_cards","focal_win_first_fork_only"],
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
