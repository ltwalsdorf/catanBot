"""Approximate the value of early draft picks from matched full games."""
from copy import deepcopy
from random import Random

from diagnose_dice_variance import dice
from planning_opening_rollouts import FEATURES, features
from run import Simulation
from train_planning_v2 import save
import validate_strong as standard


def sample(task):
    from train_opening_rollouts import seats_for,current_incumbent
    seed,offset,focal=task
    s=Simulation(seed,seats_for(current_incumbent(),seed,focal,standard.ORDERS[offset%6]),resource_observers=True)
    rng=Random(seed*4+focal)
    while s.game.phase.startswith("setup"):
        bot,v=s.decision()
        chosen=bot.choose(v)
        base_stage=sum(b is not None and b[0]==focal for b in v.buildings)
        if v.seat==focal and v.phase=="setup_settlement" and base_stage==(offset+focal)%2:
            other=sorted((a for a in v.actions if a!=chosen),key=lambda a:bot.site_value(v,a.args[0]),reverse=True)[:12]
            alternate=[other[0],rng.choice(other[1:]) if len(other)>1 else other[0]]
            if len(other)>=4:
                alt_port=next((a for a in other[1:] if any(a.args[0] in e[:2] for e in v.board.ports)),None)
                if alt_port is not None and (offset+focal)%3==0:
                    alternate[1]=alt_port
            tape=(seed*4+focal)^0x972DA82
            memo={id(x.model):x.model for x in s.bots if hasattr(x,"model")}
            def target(action):
                branch=deepcopy(s,dict(memo))
                branch.game.dice=dice(tape)
                branch.advance(action)
                for _ in range(20000):
                    if branch.game.winner is not None:
                        g=branch.game
                        margin=g.score(focal,True)-max(g.score(p,True) for p in range(4) if p!=focal)
                        return [int(g.winner==focal),margin]
                    b,view=branch.decision()
                    branch.advance(b.choose(view))
                raise RuntimeError("Unfinished opening continuation")
            anchor=target(chosen)
            before=features(bot,v,chosen.args[0])
            return [seed,focal,base_stage,[[[round(x-y,7) for x,y in zip(features(bot,v,a.args[0]),before)],
                                            target(a),anchor,a.args[0],chosen.args[0]] for a in dict.fromkeys(alternate)]]
        s.advance(chosen)
    raise RuntimeError("No opening choice")


def fit(pool,seed,boards,report,out):
    import numpy as np
    have={(r[0],r[1]):r for r in report.get("rollout_samples",[])}
    jobs=[(seed+i,i,f) for i in range(boards) for f in range(4) if (seed+i,f) not in have]
    for j,row in enumerate(pool.map(sample,jobs,chunksize=2),1):
        have[row[0],row[1]]=row
        if j%64==0:
            report["rollout_samples"]=list(have.values())
            save(out,report)
            print("rollouts",len(have),"of",boards*4,flush=True)
    rows=[have[k] for k in sorted(have)]
    pairs=[p for row in rows for p in row[3]]
    x=np.asarray([p[0] for p in pairs],np.float64)
    y=np.asarray([(p[1][0]-p[2][0])+.04*(p[1][1]-p[2][1]) for p in pairs],np.float64)
    width=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    x=x/width
    weights=[]
    for alpha in (.075,.30):
        w=np.linalg.solve(x.T@x+alpha*len(y)*np.eye(len(FEATURES)),x.T@y)/width
        weights.append([round(float(z),8) for z in w])
    report["rollout_samples"]=rows
    report["rollout_pairs"]=len(pairs)
    report["feature_names"]=FEATURES
    report["learned_weights"]=weights
    save(out,report)
    print("Fit",len(pairs),"paired opening branches",flush=True)
    return weights
