"""Compare independently stateful policies on identical incumbent trajectories."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from planning_choice_mix import KINDS, PHASES, options, policy
from run import Simulation
from train_choice_mix import init,seats_for
import validate_strong as standard


def audit(fit,pages,seed,boards):
    base=fit["incumbent_config"]
    candidate=fit["candidate"]
    roster={b["id"]:b for b in json.loads((pages/"bots.json").read_text())}
    init(str(pages/"runtime"),base,(pages/roster["graph-imitation"]["path"]).read_bytes())
    states=Counter()
    swaps=Counter()
    wins_overridden=0
    plain_parity=dict(candidate,choice_mix={**candidate["choice_mix"],"scale":0})
    for i in range(boards):
        for focal in range(4):
            b=seed+i
            sim=Simulation(b,seats_for(base,b,focal,standard.ORDERS[i%6]),resource_observers=True)
            shadow=policy(b*4+focal,focal,candidate)
            check=policy(b*4+focal,focal,plain_parity)
            for _ in range(20000):
                if sim.game.winner is not None:
                    break
                actor=sim.game.actor
                bot,v=sim.decision()
                action=bot.choose(v)
                if actor==focal:
                    probe=shadow.choose(v)
                    parity=check.choose(v)
                    assert parity==action, (b,focal,action,parity)
                    value,menu=options(bot,v,action)
                    if menu:
                        states[v.phase]+=1
                    if probe!=action:
                        assert probe in v.actions
                        swaps[f"{v.phase}:{action.kind}->{probe.kind}"]+=1
                        wins_overridden+=int(value is not None and value>=100)
                start=len(sim.game.events)
                sim.advance(action)
                shadow_view=next(sim.game.resource_views(start,[focal]))
                shadow.observe(shadow_view)
                check.observe(shadow_view)
            else:
                raise RuntimeError("Unfinished diagnostic game")
    return {"boards":boards,"seed":seed,"focal_games":boards*4,"eligible_states":dict(states),
            "disagreements":dict(swaps),"n_disagreements":sum(swaps.values()),
            "baseline_zero_scale_parity":True,"immediate_wins_overridden":wins_overridden}


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--boards",type=int,default=24)
    a=p.parse_args()
    out=audit(json.loads(a.report.read_text()),a.pages,a.seed,a.boards)
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)
    assert out["immediate_wins_overridden"]==0
