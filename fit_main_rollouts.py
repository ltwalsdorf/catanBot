"""Fit a regularized action-value correction from seeded counterfactual games."""
from copy import deepcopy
from random import Random

from diagnose_dice_variance import dice
from planning_main import FEATURES, KINDS, features
from run import Simulation
from train_planning_v2 import save
import validate_strong as standard


def sample(task):
    seed,offset,focal=task
    opponents=iter(standard.ORDERS[offset%6])
    bots=[standard.bot("incumbent" if i==focal else next(opponents),seed,i) for i in range(4)]
    s=Simulation(seed,bots,resource_observers=True)
    random=Random(seed*4+focal)
    start=2+(offset%4)
    min_turn=8+7*(offset%4)
    for _ in range(20000):
        bot,view=s.decision()
        act=bot.choose(view)
        eligible=view.phase=="main" and s.game.actor==focal and view.turn>=min_turn and view.scores[focal]>=start
        allowed=[a for a in view.actions if a.kind in KINDS and a.kind!=act.kind] if eligible and act.kind in KINDS else []
        if len(allowed) and any(a.kind!="end" for a in (act,*allowed)):
            best={}
            for a in allowed:
                rank=bot.score(view,a)
                if a.kind not in best or rank>best[a.kind][0]:
                    best[a.kind]=(rank,a)
            ranked=[a for _,a in sorted(best.values(),key=lambda x:x[0],reverse=True)]
            alternatives=[ranked[0]]+([random.choice(ranked[1:])] if len(ranked)>1 else [])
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
            return [seed,focal,view.turn,[[[round(a-b,7) for a,b in zip(features(bot,view,alt),xf)],target(alt),anchor,alt.kind,act.kind] for alt in alternatives]]
        s.advance(act)
        if s.game.winner is not None:
            return [seed,focal,None,[]]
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
        raise RuntimeError("Too few usable main-turn decisions")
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
    save(out,report)
    print("Fit",len(all_pairs),"paired branches",flush=True)
    return weights
