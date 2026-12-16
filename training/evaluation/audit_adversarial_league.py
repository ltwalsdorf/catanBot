"""Confirm legal lines and measure executed, not offered, trades on fresh boards."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from copy import deepcopy
from hashlib import sha256
from planning_winning_offer import WinningOfferBot, policy
from planning_extended_finish import certificate as predecessor_certificate
from run import Simulation
from run import simulate
from train_adversarial_league import init, seat_table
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


def seats(cfg,seed,focal,order,mode):
    return (seat_table(cfg,seed,focal,order,mode.split(":")[1]) if mode.startswith("league:")
            else seats_for(cfg,seed,focal,standard.ORDERS[order],mode=="strict"))


def evaluate(cfg,control,job):
    i,seed,focal,mode=job
    strict=mode=="strict"
    sim=Simulation(seed,seats(cfg,seed,focal,i%6,mode),resource_observers=True)
    game=sim.game
    c=Counter(); quoted=None; committed_turn=None
    reference=policy(seed*4+focal,focal,control)
    for _ in range(20000):
        if game.winner is not None:
            c.update(games=1,wins=int(game.winner==focal),end_vp=game.score(focal,True))
            c["wins_after_direct_winning_quote"]+=game.winner==focal and game.turn==committed_turn
            return c,game
        bot,v=sim.decision()
        candidate_path=v.seat==focal and hasattr(bot,"last_certificate")
        same_state=candidate_path and (v.phase.startswith("setup") or (v.phase in ("main","robber") and len(sim.actions)%5==0))
        probe=deepcopy(bot) if candidate_path and (v.scores[focal]>=6 or same_state) else None
        pending=(bot.cert_queue[0] if candidate_path and bot.cert_queue and bot.cert_turn==v.turn and
                 bot.cert_queue[0] in v.actions and v.offer is None else None)
        a=bot.choose(v)
        if pending:
            assert a==pending, "Interrupted a committed suffix"
            c["verified_committed_suffix_actions"]+=1
        if candidate_path:
            c[f"actions_{a.kind}"]+=1
        if same_state:
            comparison=deepcopy(probe)
            for attr in ("weights","policy","lookahead"):
                setattr(comparison,attr,getattr(reference,attr))
            other=comparison.choose(v)
            c["matched_public_decisions"]+=1
            if a!=other:
                assert not pending and not bot.last_certificate
                game.validate(a);game.validate(other)
                c["matched_changed"]+=1
                c["matched_changed_"+v.phase]+=1
                c[f"matched_{other.kind}_to_{a.kind}"]+=1
        quote=getattr(bot,"last_winning_quote",()) if v.seat==focal else ()
        if quote:
            assert not bot.cert_queue and quote[0]==a and game.active==focal
            game.validate(a)
            c["proactive_certified_quotes"]+=1
            c[f"cards_given_{sum(a.args[1])}"]+=1
            c[f"cards_received_{sum(a.args[2])}"]+=1
            quoted=game.turn,a.args
        elif quoted is not None and game.turn==quoted[0]:
            terms=v.offer
            if terms and (terms.target,terms.give,terms.take)==quoted[1] and terms.maker==focal:
                if a.kind=="accept":c["direct_accepts"]+=1
                if a.kind=="confirm":
                    committed_turn=game.turn
                    c["direct_confirms"]+=1
                if a.kind in ("counter","reject","cancel"):c["direct_"+a.kind]+=1
        if candidate_path and bot.last_certificate:
            line=bot.last_certificate
            c["verified_lines"]+=1
            c["new_route_vs_52"]+=not bool(predecessor_certificate(v,4,True,False,420))
            c["includes_road_building"]+=any(x.kind=="roads" for x in line)
            c["late_dev"]+=any(x.kind in ("plenty","monopoly","roads") for x in line[1:])
            c[f"proof_depth_{len(line)}"]+=1
            c[f"first_{a.kind}"]+=1
            c["changed_first"]+=WinningOfferBot.choose(probe,v)!=a
            assert game.active==focal and game.actor==focal
            if v.offer is not None:assert line[0].kind in ("confirm","cancel")
            shadow=deepcopy(game)
            rng=shadow.rng.getstate()
            for x in line:
                assert shadow.winner is None and shadow.active==focal and shadow.actor==focal
                assert x.kind in ('road','city','settlement','bank','roads','plenty','monopoly','knight','confirm','cancel','robber')
                if x.kind=="robber":assert x.args[1] is None
                shadow.validate(x)
                shadow.step(x)
                shadow.check_invariants()
            assert shadow.winner==focal,"A claimed win did not hold in the actual engine"
            assert rng==shadow.rng.getstate(),"A claimed deterministic line consumed randomness"
        sim.advance(a)
    raise RuntimeError("Unfinished certified finish audit")


def pair(cfg,control,job):
    i,seed,focal,mode=job
    checked,g=evaluate(cfg,control,job)
    base,_=simulate(seed,bots=seats(control,seed,focal,i%6,mode),resource_observers=True)
    assert base.winner is not None
    games=[{"winner":x.winner,"points":x.score(focal,True),"turn":x.turn,**summary(x,focal)}
           for x in (base,g)]
    assert checked["wins"]==int(games[1]["winner"]==focal)
    return {"seed":seed,"focal":focal,"mode":mode,"games":games},checked


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    control=r["incumbent_config"]
    cfg=r["candidate"] or r["diagnostic_candidate"]
    board_n=18
    start=16661000
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    assert cfg["parameters"]!=control["parameters"] or cfg["snake"]!=control["snake"]
    specs={}
    root=Path(__file__).resolve().parents[2]
    for name,pin in r["specialist_pins"].items():
        raw=(root/"experiments"/pin["file"]).read_bytes()
        assert sha256(raw).hexdigest()==pin["sha256"]
        trial=json.loads(raw)
        specs[name]=trial.get("candidate") or trial["diagnostic_candidate"]
    hard=r["chosen_table"]
    result=dict(board_starts=[start,start+500,start+1000],table=hard,boards_per_mode=board_n,
                label=r["selected"] or r["diagnostic_label"],diagnostic_only=r["decision"]!="promote")
    details={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),control,blob,specs)) as pool:
        for offset,(key,mode) in enumerate((("mixed","mixed"),("strict","strict"),("hard","league:"+hard))):
            jobs=[(i,start+500*offset+i,j,mode) for i in range(board_n) for j in range(4)]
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
    assert sum(result[k]["checks"]["matched_changed"] for k in ("mixed","strict","hard"))>0
    a.output.write_text(json.dumps({"summary":result,"rows":details},indent=2)+"\n")


if __name__=="__main__":
    main()
