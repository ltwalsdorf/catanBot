"""Replay every claimed certificate against the real simulator; use a fresh panel."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import argparse,json

from planning_winning_offer import WinningOfferBot
from planning_extended_finish import certificate as predecessor_certificate
from run import Simulation
from train_discard_horizon import seats_for
from league_mix import IDS,init,league_seats,order_of
from planning_winning_offer import policy
import validate_strong as standard


def evaluate(cfg,control,job):
    i,seed,focal,mode=job
    lineup=order_of(mode,i%6) if mode in IDS else standard.ORDERS[i%6]
    bots=(league_seats(cfg,seed,focal,lineup) if mode in IDS else
          seats_for(cfg,seed,focal,lineup,mode=="conservative"))
    sim=Simulation(seed,bots,resource_observers=True)
    others=iter(lineup)
    seat_roles={p:("focal" if p==focal else next(others)) for p in range(4)}
    game=sim.game
    c=Counter(); quoted=None; committed_turn=None; offer_turns=set()
    def trade_tally(kind,o):
        if focal not in (o.maker,o.target):return
        if focal==o.maker:
            rival=o.target; out,n=sum(o.give),sum(o.take)
        else:
            rival=o.maker;out,n=sum(o.take),sum(o.give)
        role=seat_roles[rival]
        c[f"{kind}_{role}_all"]+=1
        c[f"{kind}_{role}_net_cards"]+=n-out
        if out==1 and n in (2,3):c[f"{kind}_{role}_receive_1_for_{n}"]+=1
        if n==1 and out in (2,3):c[f"{kind}_{role}_pay_{out}_for_1"]+=1
    for _ in range(20000):
        if game.winner is not None:
            c.update(games=1,wins=int(game.winner==focal),end_vp=game.score(focal,True))
            c["wins_after_direct_winning_quote"]+=game.winner==focal and game.turn==committed_turn
            return c
        bot,v=sim.decision()
        candidate_path=v.seat==focal and hasattr(bot,"last_certificate")
        same_state=candidate_path and (v.phase.startswith("setup") or (v.phase in ("main","robber") and len(sim.actions)%5==0))
        probe=deepcopy(bot) if candidate_path and (v.scores[focal]>=6 or same_state) else None
        pending=(bot.cert_queue[0] if candidate_path and bot.cert_queue and bot.cert_turn==v.turn and
                 bot.cert_queue[0] in v.actions and v.offer is None else None)
        if v.seat==focal and v.offer is None and any(a.kind=="offer" for a in v.actions):
            if v.turn not in offer_turns:
                offer_turns.add(v.turn)
                c["focal_turns_with_offer_available"]+=1
        a=bot.choose(v)
        game.validate(a)
        # Closure is recorded only after the engine's trade event, not on accept.
        if v.offer and a.kind=="accept":
            trade_tally("accepted",v.offer)
        if v.seat==focal and a.kind=="offer":c["focal_quote_opportunities_used"]+=1
        if pending:
            assert a==pending, "Interrupted a committed suffix"
            c["verified_committed_suffix_actions"]+=1
        if candidate_path:
            c[f"actions_{a.kind}"]+=1
        if same_state:
            comparison=deepcopy(probe)
            reference=policy(seed*4+focal,focal,control)
            comparison.weights,comparison.policy=reference.weights,reference.policy
            comparison.lookahead=reference.lookahead
            other=WinningOfferBot.choose(comparison,v)
            c["matched_public_decisions"]+=1
            if a!=other:
                assert not pending and not bot.last_certificate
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
        event_start=len(game.events)
        sim.advance(a)
        for e in game.events[event_start:]:
            if e.kind in ("offer","counter","trade"):
                trade_tally(e.kind,e.data[0])
    raise RuntimeError("Unfinished certified finish audit")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=10661000)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text());control=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    league={k:json.loads((a.pages/roster[id]["path"]).read_text()) for k,id in IDS.items()}
    out={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,blob,league)) as pool:
        for mode,offset in (("ordinary",0),("conservative",500),("premium",1000),("defense",1000),("offer",1500)):
            jobs=[(i,a.seed+i+offset,f,mode) for i in range(a.boards) for f in range(4)]
            for name,cfg in (("incumbent",control),("candidate",r["candidate"])):
                tally=Counter()
                for v in pool.map(partial(evaluate,cfg,control),jobs,chunksize=2):tally.update(v)
                out.setdefault(mode,{})[name]=dict(sorted(tally.items()))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":main()
