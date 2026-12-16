"""Generate paired buy vs. next-best alternative continuation outcomes."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace

from diagnose_dice_variance import dice
from planning_buy_rollouts import FEATURES, features
from run import Simulation
from simulator import Action
from train_planning_v2 import save
import validate_strong as standard

BUY=Action("buy")


def sample(task):
    from train_buy_rollouts import current_incumbent,seats_for
    seed,offset,focal=task
    s=Simulation(seed,seats_for(current_incumbent(),seed,focal,standard.ORDERS[offset%6]),resource_observers=True)
    target_points=(3,5,7)[(offset+focal)%3]
    while s.game.winner is None:
        bot,v=s.decision()
        act=bot.choose(v)
        if v.seat==focal and v.phase=="main" and not v.offer and v.scores[focal]>=target_points and BUY in v.actions:
            if act==BUY:
                rng,old_offer=bot.rng.getstate(),bot.last_offer
                alt=bot.choose(replace(v,actions=tuple(a for a in v.actions if a!=BUY)))
                bot.rng.setstate(rng)
                bot.last_offer=old_offer
            else:
                alt=act
            visible=Counter(e.data[1] for e in s.game.events if e.kind=="development" and e.viewers is None)
            tape=(seed*4+focal)^0x7BBC420
            memo={id(b.model):b.model for b in s.bots if hasattr(b,"model")}
            def evaluate(action):
                branch=deepcopy(s,dict(memo))
                branch.game.dice=dice(tape)
                if action.kind=="offer":
                    branch.bots[focal].last_offer=v.turn
                branch.advance(action)
                for _ in range(20000):
                    if branch.game.winner is not None:
                        g=branch.game
                        margin=g.score(focal,True)-max(g.score(i,True) for i in range(4) if i!=focal)
                        return [int(g.winner==focal),margin]
                    b,new_view=branch.decision()
                    branch.advance(b.choose(new_view))
                raise RuntimeError("Unfinished buy continuation")
            return [seed,focal,target_points,alt.kind,list(features(v,visible)),evaluate(BUY),evaluate(alt)]
        s.advance(act)
    return [seed,focal,target_points]


def fit(pool,seed,boards,report,out):
    import numpy as np
    have={(r[0],r[1]):r for r in report.get("rollout_samples",[])}
    tasks=((seed+i,i,f) for i in range(boards) for f in range(4) if (seed+i,f) not in have)
    for j,row in enumerate(pool.map(sample,tasks,chunksize=2),1):
        have[row[0],row[1]]=row
        if j%64==0:
            report["rollout_samples"]=list(have.values())
            save(out,report)
            print("buy forks",len(have),"of",boards*4,flush=True)
    rows=[have[k] for k in sorted(have)]
    eligible=[r for r in rows if len(r)>3]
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
    print("Fit",len(eligible),"paired buy vs alternative continuations",flush=True)
    return weights
