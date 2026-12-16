"""Fit a regularized action-value correction from seeded counterfactual games."""
from copy import deepcopy
from random import Random

from diagnose_dice_variance import dice
from planning_choice_mix import FEATURES, features, options
from run import Simulation
from train_planning_v2 import save
import validate_strong as standard


def sample(task):
    seed,offset,focal=task
    from train_choice_mix import current_incumbent,seats_for
    s=Simulation(seed,seats_for(current_incumbent(),seed,focal,standard.ORDERS[offset%6]),resource_observers=True)
    rng=Random(seed*4+focal)
    phase=("main","main","robber","roll","free_road")[(offset+focal)%5]
    target_points=(3,5,6)[(offset+focal//2)%3]
    for _ in range(20000):
        bot,view=s.decision()
        act=bot.choose(view)
        eligible=view.seat==focal and view.phase==phase and view.scores[focal]>=target_points
        _,menu=options(bot,view,act) if eligible else (None,())
        if menu:
            alternatives=[menu[0][1]]+([rng.choice(menu[1:])[1]] if len(menu)>1 else [])
            tape=(seed*4+focal)^0xF97431AD
            memo={id(x.model):x.model for x in s.bots if hasattr(x,"model")}
            def target(action):
                branch=deepcopy(s,dict(memo))
                branch.game.dice=dice(tape)
                branch.advance(action)
                for i in range(20000):
                    if branch.game.winner is not None:
                        g=branch.game
                        margin=g.score(focal,True)-max(g.score(p,True) for p in range(4) if p!=focal)
                        return [int(g.winner==focal),margin]
                    b,v=branch.decision()
                    branch.advance(b.choose(v))
                raise RuntimeError("Unfinished training continuation")
            anchor=target(act)
            xf=features(bot,view,act)
            return [seed,focal,view.turn,[[[round(a-b,7) for a,b in zip(features(bot,view,alt),xf)],target(alt),anchor,alt.kind,act.kind] for alt in alternatives],phase]
        s.advance(act)
        if s.game.winner is not None:
            return [seed,focal,None,[],phase]
    raise RuntimeError("Unfinished training setup")


def fit(pool,seed,boards,report,out):
    import numpy as np
    have={(r[0],r[1]):r for r in report.get("rollout_samples",[])}
    jobs=[(seed+i,i,focal) for i in range(boards) for focal in range(4) if (seed+i,focal) not in have]
    for j,row in enumerate(pool.map(sample,jobs,chunksize=2),1):
        have[row[0],row[1]]=row
        if j%48==0:
            report["rollout_samples"]=list(have.values())
            save(out,report)
            print("rollouts",len(have),"of",boards*4,flush=True)
    rows=[have[k] for k in sorted(have)]
    all_pairs=[p for row in rows for p in row[3]]
    if len(all_pairs)<64:
        raise RuntimeError("Too few usable choices")
    x=np.asarray([p[0] for p in all_pairs],dtype=np.float64)
    y=np.asarray([(p[1][0]-p[2][0])+.035*(p[1][1]-p[2][1]) for p in all_pairs],dtype=np.float64)
    # Scale features then shrink each coefficient to counter noisy trajectory labels.
    standard_dev=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    z=x/standard_dev
    weights=[]
    for strength in (.1,.4):
        regularizer=strength*len(all_pairs)*np.eye(len(FEATURES))
        w=np.linalg.solve(z.T@z+regularizer,z.T@y)/standard_dev
        weights.append([round(float(a),8) for a in w])
    report["rollout_samples"]=rows
    report["learned_weights"]=weights
    report["rollout_pairs"]=len(all_pairs)
    report["feature_names"]=list(FEATURES)
    report["pair_phases"]={phase:sum(len(row[3]) for row in rows if row[4]==phase) for phase in sorted({r[4] for r in rows})}
    save(out,report)
    print("Fit",len(all_pairs),"paired branches",flush=True)
    return weights
