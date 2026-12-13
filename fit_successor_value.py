"""Train on board-paired continuations of sampled distinct legal successors."""
from copy import deepcopy
from random import Random
from collections import Counter
from diagnose_dice_variance import dice
from planning_successor_value import FEATURES,eligible,menu
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

def draw(job):
    seed,i,focal,strict=job
    game=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=game.game
    rng=Random(seed*4+focal)
    lower=(8,16,24,32,44,52)[(i+focal)%6]
    offset=rng.randrange(3)
    for _ in range(20000):
        if g.winner is not None:return [seed,i,focal,strict,None]
        b,v=game.decision()
        queued=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==focal and v.turn>=lower and eligible(b,v,a,queued):
            rows=menu(b,v,a)
            if rows and not offset:
                # Fit outcomes for both a near-tie and a board/hand trade-off,
                # instead of sampling only a small set of rare action types.
                tops=sorted(rows,key=lambda t:-t[2])
                alt=[tops[0]]
                others=[q for q in tops[1:] if q[0].kind!=tops[0][0].kind]
                if others:alt.append(rng.choice(others))
                elif len(tops)>1:alt.append(rng.choice(tops[1:]))
                memo={}
                for t in game.bots:
                    x=getattr(t,"bot",t)
                    if hasattr(x,"model"):memo[id(x.model)]=x.model
                turn=v.turn
                pts=g.score(focal,True)
                tapes=[(seed*4+focal)^salt^turn for salt in (0x11081EE1,0x598851C3)]
                def run(action,tape):
                    f=deepcopy(game,dict(memo));m=f.game
                    m.dice=dice(tape)
                    f.advance(action)
                    soon=None
                    for _ in range(20000):
                        if soon is None and (m.turn>=turn+8 or m.winner is not None):
                            soon=m.score(focal,True)-pts
                        if m.winner is not None:
                            return [int(m.winner==focal),m.score(focal,True)-max(m.score(p,True)
                                       for p in range(4) if p!=focal),soon]
                        bot,obs=f.decision()
                        f.advance(bot.choose(obs))
                    raise RuntimeError("Unfinished successor branch")
                return [seed,i,focal,strict,[v.turn,v.scores[focal],a.kind,[run(a,t) for t in tapes],
                       [[q.kind,list(x),[run(q,t) for t in tapes]] for q,x,gap in alt]]]
            if rows:offset-=1
        game.advance(a)
    raise RuntimeError("Unfinished source game")

def fit(pool,a,r):
    import numpy as np
    base=12111000+(500000 if a.smoke else 0)
    sizes=(5,5) if a.smoke else (96,72)
    rows={(q[0],q[2]):q for q in r.get("rollout_samples",[])}
    jobs=[(start+i,i,s,strict) for start,n,strict in ((base,sizes[0],False),(base+3200,sizes[1],True))
          for i in range(n) for s in range(4) if (start+i,s) not in rows]
    for j,q in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[q[0],q[2]]=q
        if j%72==0:
            r["rollout_samples"]=list(rows.values())
            save(a.output,r)
            print("Successor source games",len(rows),"/",sum(sizes)*4,flush=True)
    r["rollout_samples"]=[rows[k] for k in sorted(rows)]
    def partition(held):
        x=[];y=[];w=[]
        for _,i,_,strict,q in rows.values():
            if q is None or (i%5==0)!=held:continue
            _,_,_,base_samples,alt=q
            for _,features,challenger in alt:
                x.append(features)
                term=[];tempo=[]
                for u,t in zip(challenger,base_samples):
                    term.append(u[0]-t[0]+.028*(u[1]-t[1]))
                    tempo.append((u[2]-t[2])*.75)
                w.append((.85 if strict else 1.)/len(alt))
                y.append((np.mean(term),np.mean(tempo)))
        return list(map(np.asarray,(x,y,w)))
    x,y,w=partition(False);hx,hy,hw=partition(True)
    if len(x)<(4 if a.smoke else 120) or len(hx)<(3 if a.smoke else 25):
        raise RuntimeError("Insufficient held-out successor comparisons")
    rms=np.maximum(.13,np.sqrt(np.average(x*x,weights=w,axis=0)))
    z=x/rms
    models={};diag={}
    for name,reg,mix in (("terminal",.18,0),("tempo",.20,.18),("regular",.42,.10)):
        lhs=z.T@(z*w[:,None])+reg*w.sum()*np.eye(len(FEATURES))
        weights=np.linalg.solve(lhs,z.T@(w*(y[:,0]+mix*y[:,1])))/rms
        models[name]=[round(float(x),8) for x in weights]
        diag[name]=float(np.average((hx@weights-hy[:,0])**2,weights=hw))
    cases=[q for *_,q in rows.values() if q is not None]
    r["fit_diagnostics"]={"eligible_games":len(cases),"source_games":len(rows),
         "fit_pairs":len(x),"held_pairs":len(hx),
         "anchor_actions":dict(Counter(q[2] for q in cases)),
         "alternative_actions":dict(Counter(k for q in cases for k,*_ in q[4])),
         "null_mse":float(np.average(hy[:,0]**2,weights=hw)),"held_terminal_mse":diag}
    r["learned_weights"]=models
    save(a.output,r)
    print("Fit successor",r["fit_diagnostics"],flush=True)
    return models
