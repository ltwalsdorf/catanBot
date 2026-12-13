"""Collect paired Knight play now vs reserve for the rest of this turn."""
from copy import deepcopy
from dataclasses import replace

from diagnose_dice_variance import dice
from planning_knight_rollouts import FEATURES, features
from run import Simulation
from simulator import Action
from train_planning_v2 import save
import validate_strong as standard

KNIGHT=Action("knight")


def without_knight(bot,view):
    return bot.choose(replace(view,actions=tuple(a for a in view.actions if a!=KNIGHT)))


def sample(task):
    from train_knight_rollouts import current_incumbent,seats_for
    seed,offset,focal=task
    s=Simulation(seed,seats_for(current_incumbent(),seed,focal,standard.ORDERS[offset%6]),resource_observers=True)
    stage=("roll","main")[(offset+focal)%2]
    target=(3,5,7)[(offset+focal//2)%3]
    for _ in range(20000):
        if s.game.winner is not None:
            return [seed,focal,target,stage]
        bot,v=s.decision()
        eligible=(v.seat==focal and KNIGHT in v.actions and v.scores[focal]>=target
                  and bot.score(v,KNIGHT)<100)
        if eligible and v.phase==stage:
            tape=(seed*4+focal)^0x8718AA
            memo={id(b.model):b.model for b in s.bots if hasattr(b,"model")}
            def evaluate(wait):
                branch=deepcopy(s,dict(memo))
                branch.game.dice=dice(tape)
                if not wait:
                    branch.advance(KNIGHT)
                for _ in range(20000):
                    if branch.game.winner is not None:
                        g=branch.game
                        margin=g.score(focal,True)-max(g.score(i,True) for i in range(4) if i!=focal)
                        return [int(g.winner==focal),margin]
                    b,obs=branch.decision()
                    if wait and obs.turn==v.turn and obs.seat==focal and KNIGHT in obs.actions and b.score(obs,KNIGHT)<100:
                        next_action=without_knight(b,obs)
                    else:
                        next_action=b.choose(obs)
                    branch.advance(next_action)
                raise RuntimeError("Unfinished Knight continuation")
            return [seed,focal,target,stage,list(features(v)),evaluate(False),evaluate(True)]
        act=(Action("roll") if eligible and stage=="main" and v.phase=="roll"
             else bot.choose(v))
        s.advance(act)
    raise RuntimeError("Unfinished base trajectory")


def fit(pool,seed,boards,report,out):
    import numpy as np
    have={(r[0],r[1]):r for r in report.get("rollout_samples",[])}
    jobs=((seed+i,i,f) for i in range(boards) for f in range(4) if (seed+i,f) not in have)
    for j,row in enumerate(pool.map(sample,jobs,chunksize=2),1):
        have[row[0],row[1]]=row
        if j%64==0:
            report["rollout_samples"]=list(have.values())
            save(out,report)
            print("Knight forks",len(have),"of",boards*4,flush=True)
    rows=[have[k] for k in sorted(have)]
    eligible=[r for r in rows if len(r)>4]
    x=np.asarray([r[4] for r in eligible],np.float64)
    y=np.asarray([(r[5][0]-r[6][0])+.03*(r[5][1]-r[6][1]) for r in eligible],np.float64)
    width=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    x=x/width
    weights=[]
    for alpha in (.075,.30):
        w=np.linalg.solve(x.T@x+alpha*len(y)*np.eye(len(FEATURES)),x.T@y)/width
        weights.append([round(float(v),8) for v in w])
    report["rollout_samples"]=rows
    report["rollout_pairs"]=len(eligible)
    report["feature_names"]=FEATURES
    report["learned_weights"]=weights
    save(out,report)
    print("Fit",len(eligible),"matched Knight play vs hold branches",flush=True)
    return weights
