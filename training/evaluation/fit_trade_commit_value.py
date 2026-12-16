"""Estimate the effect of executing the same already-accepted trade."""
from copy import deepcopy
from collections import Counter
from diagnose_dice_variance import dice
from planning_trade_commit_value import YES,NO,FEATURES,eligible,encode
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

def draw(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game
    for _ in range(20000):
        if g.winner is not None:return [seed,i,focal,strict,None]
        b,v=sim.decision()
        locked=bool(getattr(b,"cert_queue",()))
        move=b.choose(v)
        if v.seat==focal and v.turn>=i%5*10 and eligible(b,v,locked):
            data=encode(b,v)
            if data is not None:
                other=v.offer.target if v.offer.maker==focal else v.offer.maker
                turn=v.turn
                other_turn=turn+(other-focal)%4
                memo={}
                for t in sim.bots:
                    x=getattr(t,"bot",t)
                    if hasattr(x,"model"):memo[id(x.model)]=x.model
                def forward(action,tape):
                    f=deepcopy(sim,dict(memo));m=f.game
                    m.dice=dice(tape)
                    f.advance(action)
                    own=points=0
                    opp=opp_points=None
                    for _ in range(20000):
                        if m.winner is not None:
                            return [int(m.winner==focal),int(m.winner==other),
                                    m.score(focal,True)-max(m.score(p,True) for p in range(4) if p!=focal),
                                    own,points,opp,opp_points,int(m.turn<other_turn)]
                        bot,obs=f.decision()
                        if m.turn==other_turn and m.phase=="main" and m.offer is None and opp is None:
                            opp=opp_points=0
                        a=bot.choose(obs)
                        if a.kind in ("city","settlement","buy","road"):
                            if m.turn==turn and obs.seat==focal:
                                own+=1;points+=a.kind in ("city","settlement")
                            if m.turn==other_turn and opp is not None and obs.seat==other:
                                opp+=1;opp_points+=a.kind in ("city","settlement")
                        f.advance(a)
                    raise RuntimeError("Unfinished paired commit continuation")
                tapes=tuple((seed*4+focal)^salt^turn for salt in (0x64C14C81,0x145BA636))
                return [seed,i,focal,strict,[turn,other,move.kind,list(data),
                        [forward(YES,t) for t in tapes],[forward(NO,t) for t in tapes]]]
        sim.advance(move)
    raise RuntimeError("Unfinished source game")

def fit(pool,a,report):
    import numpy as np
    rows={(r[0],r[2]):r for r in report.get("rollout_samples",[])}
    base=11911000+(500000 if a.smoke else 0)
    sizes=(4,3) if a.smoke else (84,66)
    jobs=[(start+i,i,f,s) for start,n,s in ((base,sizes[0],False),(base+3000,sizes[1],True))
          for i in range(n) for f in range(4) if (start+i,f) not in rows]
    for k,r in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[r[0],r[2]]=r
        if k%60==0:
            report["rollout_samples"]=list(rows.values());save(a.output,report)
            print("Commit contexts",len(rows),"/",sum(sizes)*4,flush=True)
    report["rollout_samples"]=[rows[k] for k in sorted(rows)]
    def partition(held):
        x=[];targets=[];w=[]
        for _,i,_,strict,q in rows.values():
            if q is None or ((i%5==0)!=held):continue
            turn,p,old,f,yes,no=q
            win=[];tempo=[]
            for a,b in zip(yes,no):
                win.append(a[0]-b[0]+.024*(a[2]-b[2])-.045*(a[1]-b[1]))
                rival=.65*(a[6]-b[6])+.11*(a[5]-b[5]) if a[5] is not None and b[5] is not None else 0
                tempo.append(.72*(a[4]-b[4])+.14*(a[3]-b[3])-rival)
            x.append(f);targets.append((np.mean(win),np.mean(tempo)));w.append(.82 if strict else 1.)
        return list(map(np.asarray,(x,targets,w)))
    x,y,w=partition(False);hx,hy,hw=partition(True)
    if len(x)<(3 if a.smoke else 100) or len(hx)<(2 if a.smoke else 25):
        raise RuntimeError("Insufficient board-held trade confirmation cases")
    rms=np.maximum(.15,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/rms
    models={};diag={}
    for name,regularizer,gradient in (("terminal",.18,0),("tempo",.18,.18),("smooth",.35,.09)):
        lhs=z.T@(z*w[:,None])+regularizer*w.sum()*np.eye(len(FEATURES))
        coef=np.linalg.solve(lhs,z.T@((y[:,0]+gradient*y[:,1])*w))/rms
        models[name]=[round(float(t),8) for t in coef]
        diag[name]=float(np.average((hx@coef-hy[:,0])**2,weights=hw))
    eligible=[q for *_,q in rows.values() if q]
    report["fit_diagnostics"]={"cases":len(eligible),"train":len(x),"held":len(hx),"all_source_games":len(rows),
         "anchor_counts":dict(Counter(q[2] for q in eligible)),
         "null_mse":float(np.average(hy[:,0]**2,weights=hw)),"held_terminal_mse":diag,
         "confirm_wins":sum(sum(q[0] for q in f[4]) for f in eligible),
         "cancel_wins":sum(sum(q[0] for q in f[5]) for f in eligible),
         "missing_target_main":sum(sum(q[5] is None for q in f[4]+f[5]) for f in eligible)}
    report["learned_weights"]=models
    save(a.output,report)
    print("Fit trade commit",report["fit_diagnostics"],flush=True)
    return models
