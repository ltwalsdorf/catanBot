"""Collect the exact city/settlement decisions absent from generic sampling."""
from copy import deepcopy
from collections import Counter
from diagnose_dice_variance import dice
from planning_build_swap import FEATURES,DIRECTIONS,pair
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

OBJECTIVES={"terminal":(.30,0.),"tempo":(.36,.15),"direct":(.57,.06)}
FLOORS=(.02,.045,.075)
def draw(job):
    seed,i,focal,strict=job
    shadow=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    m=shadow.game
    taken=[]
    previous=None
    for _ in range(20000):
        if m.winner is not None:return [seed,i,focal,strict,taken]
        t,v=shadow.decision()
        lock=bool(getattr(t,"cert_queue",()))
        anchor=t.choose(v)
        if v.seat==focal and previous!=v.turn and len(taken)<2:
            alt=pair(t,v,anchor,lock)
            if alt is not None:
                b,x=alt; turn=v.turn
                previous=turn
                memo={}
                for bot in shadow.bots:
                    bot=getattr(bot,"bot",bot)
                    if hasattr(bot,"model"):memo[id(bot.model)]=bot.model
                current=m.score(focal,True)
                tapes=tuple((seed*4+focal)^salt^turn for salt in (0x6B8BE911,0x14CCDD43,0x0385A19C))
                def forward(a,d):
                    f=deepcopy(shadow,dict(memo));g=f.game
                    g.dice=dice(d)
                    f.advance(a)
                    near=None
                    for _ in range(20000):
                        if near is None and (g.turn>=turn+8 or g.winner is not None):
                            near=g.score(focal,True)-current
                        if g.winner is not None:
                            return [int(g.winner==focal),g.score(focal,True)-max(g.score(p,True)
                                        for p in range(4) if p!=focal),near]
                        bot,obs=f.decision()
                        f.advance(bot.choose(obs))
                    raise RuntimeError("Unfinished build comparison")
                taken.append([turn,anchor.kind,b.kind,list(x),[forward(anchor,d) for d in tapes],
                              [forward(b,d) for d in tapes]])
                if len(taken)==2:return [seed,i,focal,strict,taken]
        shadow.advance(anchor)
    raise RuntimeError("Unfinished source game")

def fit(pool,a,r):
    import numpy as np
    base=12211000+(500000 if a.smoke else 0)
    sizes=(8,7) if a.smoke else (155,110)
    rows={(q[0],q[2]):q for q in r.get("rollout_samples",[])}
    jobs=[(start+i,i,s,strict) for start,n,strict in ((base,sizes[0],False),(base+3200,sizes[1],True))
          for i in range(n) for s in range(4) if (start+i,s) not in rows]
    for j,q in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[q[0],q[2]]=q
        if j%100==0:
            r["rollout_samples"]=list(rows.values())
            save(a.output,r)
            print("Build swap fit traces",len(rows),"/",sum(sizes)*4,flush=True)
    r["rollout_samples"]=[rows[k] for k in sorted(rows)]
    by={k:([[],[],[]],[[],[],[]]) for k in DIRECTIONS}
    for _,i,_,strict,cases in r["rollout_samples"]:
        for _,k,op,x,old,new in cases:
            xs,targets,w=by[k][i%4==0]
            xs.append(x)
            fin=[];near=[]
            for old_result,new_result in zip(old,new):
                fin.append(new_result[0]-old_result[0]+.03*(new_result[1]-old_result[1]))
                near.append(.62*(new_result[2]-old_result[2]))
            targets.append((np.mean(fin),np.mean(near)))
            w.append((.88 if strict else 1.)/len(cases))
    # A direction must have its own board-held cases; never infer the
    # inverse direction from someone else's outcome or fit-only success.
    support=(3,2) if a.smoke else (24,8)
    options={}
    diag={}
    for k,((x,y,w),(hx,hy,hw)) in by.items():
        diag[k]={"train":len(x),"held":len(hx),"support_floor":list(support),"arms":{}}
        if len(x)<support[0] or len(hx)<support[1]:
            continue
        x,y,w,hx,hy,hw=map(np.asarray,(x,y,w,hx,hy,hw))
        rms=np.maximum(.13,np.sqrt(np.average(x*x,axis=0,weights=w)))
        z=x/rms
        diag[k]["held_null_mse"]=float(np.average(hy[:,0]**2,weights=hw))
        for name,(reg,mix) in OBJECTIVES.items():
            lhs=z.T@(z*w[:,None])+reg*w.sum()*np.eye(len(FEATURES))
            beta=np.linalg.solve(lhs,z.T@(w*(y[:,0]+mix*y[:,1])))/rms
            estimate=hx@beta
            for floor in FLOORS:
                sel=estimate>floor
                n=int(sel.sum())
                utility=float(np.average(hy[sel,0],weights=hw[sel])) if n else 0.
                # No behavior on a direction that cannot clear the same
                # action-specific support and signed-gain floor on fit holdout.
                eligible=(n>=(1 if a.smoke else 4) and utility>0)
                diag[k]["arms"][f"{name}:{floor}"]={"exposed":n,"mean_held_terminal_gain":utility,
                        "held_mse":float(np.average((estimate-hy[:,0])**2,weights=hw)),"enabled":eligible}
                if eligible:
                    options.setdefault((name,floor),{})[k]=[round(float(q),8) for q in beta]
    r["fit_diagnostics"]={"directions":diag,"source_games":len(rows),
                         "cases":sum(len(q[4]) for q in rows.values()),
                         "matched_dice_tapes_per_branch":3,"holdout":"by board offset modulo 4"}
    r["learned_support"]={f"{k}:{f}":sorted(h) for (k,f),h in options.items()}
    save(a.output,r)
    print("Build swap exact fit",r["fit_diagnostics"],flush=True)
    return options
