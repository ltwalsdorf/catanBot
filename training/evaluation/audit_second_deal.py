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
from planning_second_deal import ARCH,KEYS
from simulator import Action
from train_discard_horizon import seats_for
from train_second_deal import init
import validate_strong as standard


def evaluate(cfg,control,job):
    i,seed,focal,strict=job
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    game=sim.game
    c=Counter(); quoted=None; committed_turn=None; follow=None
    for _ in range(20000):
        if game.winner is not None:
            c.update(games=1,wins=int(game.winner==focal),end_vp=game.score(focal,True))
            c["wins_after_direct_winning_quote"]+=game.winner==focal and game.turn==committed_turn
            if hasattr(sim.bots[focal],"second_end_checks"):
                f=sim.bots[focal]
                for k in ("second_end_checks","nominated","closed","rejected","countered"):
                    c[k]+=getattr(f,k)
            return c
        bot,v=sim.decision()
        candidate_path=v.seat==focal and hasattr(bot,"last_certificate")
        same_state=(candidate_path and hasattr(bot,"shadow_off") and v.phase=="main" and
                    v.offer is None and bot.on_own_turn and len(bot.deals)==1 and not bot.checked)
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
            reference=deepcopy(probe)
            reference.shadow_off=True
            original=reference.choose(v)
            c["matched_public_decisions"]+=1
            if a!=original:
                game.validate(a);game.validate(original)
                assert not pending and not bot.last_certificate and not reference.last_certificate
                c["changed"]+=1
                assert a.kind=="offer" and original.kind=="end"
                assert len(bot.deals)==1 and bot.attempted
                assert bot.last_second_deal and not bot.cert_queue
                z=bot.last_second_deal
                c["certified_quote" if z[1]=="finish" else "construction_quote"]+=1
                if z[1]=="finish":
                    shadow=deepcopy(game)
                    shadow.step(a)
                    if Action("accept") in shadow.legal_actions():
                        shadow.step(Action("accept"))
                        assert Action("confirm") in shadow.legal_actions()
                        shadow.step(Action("confirm"))
                        rng=shadow.rng.getstate()
                        for x in z[2]:
                            shadow.validate(x);shadow.step(x);shadow.check_invariants()
                        assert shadow.winner==focal and rng==shadow.rng.getstate()
                        c["tested_conditional_certificates"]+=1
        if follow and game.turn>follow[0]:
            if follow[2]:c["confirmed_without_target_build"]+=1
            follow=None
        if (follow and follow[2] and candidate_path and a.kind in follow[1]):
            c["confirmed_into_concrete_build"]+=1
            follow=None
        if candidate_path and getattr(bot,"last_second_deal",()) and bot.last_second_deal[1]=="build":
            follow=game.turn,bot.last_second_deal[2],False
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
        prior_closed=getattr(sim.bots[focal],"closed",0)
        sim.advance(a)
        if follow and getattr(sim.bots[focal],"closed",0)>prior_closed:
            follow=follow[0],follow[1],True
    raise RuntimeError("Unfinished certified finish audit")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--seed",type=int,default=12861000)
    p.add_argument("--boards",type=int,default=30)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text());control=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    blob=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    fallback=r["candidate"] is None
    cfg=r["candidate"] or {**control,"architecture":ARCH,
         "second_deal":dict(zip(KEYS,(.08,.055,2,True,False,True)))}
    out={"monitor_only":fallback}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),control,blob)) as pool:
        for mode,strict in (("ordinary",False),("conservative",True)):
            jobs=[(i,a.seed+i+500*strict,f,strict) for i in range(a.boards) for f in range(4)]
            for name,cfg in (("incumbent",control),("monitor" if fallback else "candidate",cfg)):
                tally=Counter()
                for v in pool.map(partial(evaluate,cfg,control),jobs,chunksize=2):tally.update(v)
                out.setdefault(mode,{})[name]=dict(sorted(tally.items()))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":main()
