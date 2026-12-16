"""Learn a counteroffer dose response from real replies and funded construction."""
from copy import deepcopy
from random import Random
from collections import Counter
from diagnose_dice_variance import dice
from planning_counter_price import menu,FEATURES
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

def draw(job):
    seed,i,p,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    start=(1,9,18,27,36,45)[(i+p)%6]
    rng=Random(seed*4+p)
    for _ in range(15000):
        g=sim.game
        if g.winner is not None or g.turn>125:return [seed,i,p,strict,None]
        b,v=sim.decision()
        pending=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==p and v.turn>=start:
            x,options=menu(b,v,a,pending)
            if options:
                b,y=rng.choice(options)
                memo={}
                for z in sim.bots:
                    model=getattr(getattr(z,"bot",z),"model",None)
                    if model is not None:memo[id(model)]=model
                turn=g.turn; rival=a.args[0]
                horizon=turn+(p-rival)%4+1
                tape_base=((seed*4+p)*256+turn)*16
                def branch(move,k):
                    s=deepcopy(sim,dict(memo));m=s.game
                    m.dice=dice(tape_base+2*k)
                    m.rng.seed(tape_base+2*k+1)
                    origin=[m.score(j,True) for j in range(4)]
                    before=len(m.events)
                    s.advance(move)
                    immediate=None
                    done=0
                    builds=[0.,0.]
                    for _ in range(2500):
                        if m.winner is not None or m.turn>=horizon:
                            delta=m.score(p,True)-origin[p]
                            threat=m.score(rival,True)-origin[rival]
                            gain=int(m.winner==p)-.6*int(m.winner is not None and m.winner!=p)
                            return [immediate,done,delta,threat,*builds,gain]
                        bot,w=s.decision();t=bot.choose(w)
                        if immediate is None:immediate=t.kind
                        if t.kind in ("city","settlement","buy") and m.actor in (p,rival):
                            builds[int(m.actor==rival)]+= .25 if t.kind=="buy" else 1.
                        s.advance(t)
                        for e in m.events[before:]:
                            if e.kind=="trade":
                                o=e.data[0]
                                if (o.maker,o.target,o.give,o.take)==(p,*move.args):
                                    done=1
                        before=len(m.events)
                    raise RuntimeError("Unfinished counter-price branch")
                old=[branch(a,k) for k in range(5)]
                new=[branch(b,k) for k in range(5)]
                return [seed,i,p,strict,[turn,[a.kind,a.args],[b.kind,b.args],
                    [round(z,8) for z in x],[round(z,8) for z in y],old,new,len(options)]]
        sim.advance(a)
    raise RuntimeError("Unfinished counter-price source")

def value(out,price):
    _,done,vp,rv,build,rbuild,win=out
    return .68*vp-.22*rv+.24*build-.12*rbuild+.55*win+(.10+.07*price)*done

def fit(pool,a,report,calibration):
    rows={(r[0],r[2]):r for r in report.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)
          if (s+i,p) not in rows]
    for j,r in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[r[0],r[2]]=r
        if j%80==0:
            report["labels_raw"]=[rows[k] for k in sorted(rows)];save(a.output,report)
            print("Counter price source games",len(rows),flush=True)
    report["labels_raw"]=[rows[k] for k in sorted(rows)]
    def atoms(held):
        out=[]
        for seed,i,p,strict,row in rows.values():
            if row is None or (i%4==0)!=held:continue
            turn,a,b,x,y,old,new,n=row
            close0=np.mean([q[1] for q in old]);close1=np.mean([q[1] for q in new])
            d=np.array([value(v,y[1])-value(u,x[1]) for u,v in zip(old,new)])
            out.append((x,y,close0,close1,d.mean(),d[:2].mean(),d[2:].mean(),seed,strict))
        return out
    fit,hold=atoms(False),atoms(True)
    support=(8,4,2) if a.smoke else (200,65,15)
    report["fit_counts"]={"sources":len(rows),"train":len(fit),"held":len(hold),"tapes":5,
       "held_boards":len({q[7] for q in hold}),"prices":{"lower":sum(q[1][1]<q[0][1] for q in [*fit,*hold]),
       "higher":sum(q[1][1]>q[0][1] for q in [*fit,*hold])}}
    if len(fit)<support[0] or len(hold)<support[1]:
        save(a.output,report)
        return {},{}
    X,Y,C0,C1,Q,*_=(np.asarray(t) for t in zip(*fit))
    U,V,J0,J1,D,D1,D2,B,S=(np.asarray(t) for t in zip(*hold))
    joined=np.concatenate((X,Y));c=np.concatenate((C0,C1))
    rms=np.maximum(.20,np.sqrt(np.mean(joined**2,axis=0)))
    A=joined/rms
    sig=lambda z:1/(1+np.exp(-np.clip(z,-22,22)))
    beta=np.zeros(len(FEATURES))
    for _ in range(450):
        e=sig(A@beta)-c
        beta-=.17*(A.T@e/len(A)+.075*beta*(np.arange(len(beta))!=0))
    beta=beta/rms
    # Conservative opponents never give away cards on a completed deal; do not
    # present that structural property as independent proof of opponent intent.
    q0,q1=sig(U@beta),sig(V@beta)
    close_mse=float(np.mean((np.r_[q0,q1]-np.r_[J0,J1])**2))
    null_close_mse=float(np.mean((c.mean()-np.r_[J0,J1])**2))
    out={};rank={}
    d=(Y-X)/rms
    h=V-U
    null=float(np.mean(D**2))
    for reg in (.065,.20):
        w=np.linalg.solve(d.T@d+reg*len(d)*np.eye(len(FEATURES)),d.T@Q)/rms
        for weight in (0.,.6,1.):
            pred=h@w+weight*(q1*(.07+.075*V[:,1]+.15*np.maximum(-.4,V[:,2]))
                             -q0*(.07+.075*U[:,1]+.15*np.maximum(-.4,U[:,2])))
            mse=float(np.mean((pred-D)**2))
            for floor in (.010,.026,.055):
                m=pred>floor
                n=int(m.sum());nb=len(set(B[m]))
                avg=lambda z:float(np.mean(z[m])) if n else 0.
                parts=[avg(D1),avg(D2)]
                actual=avg(D); cl=avg(J1-J0)
                net=avg(J1*(1+V[:,1])-J0*(1+U[:,1]))
                approve=n>=support[2] and nb>=support[2]*.68 and min(parts)>.008 and actual>.032 and net>=-.018 and mse<null-.00035
                k=f"{reg}:{weight}:{floor}"
                rank[k]={"exposed":n,"exposed_boards":nb,"cycle_gain":actual,"split_gain":parts,
                         "completion_change":cl,"net_cards_change":net,"mse":mse,
                         "raised":int(sum((V[:,1]>U[:,1]) & m)),"lowered":int(sum((V[:,1]<U[:,1]) & m)),
                         "mixed_exposed":int(sum(m & ~S)),"eligible":bool(approve)}
                if approve:out[k]={"close":np.round(beta,8).tolist(),"outcome":np.round(w,8).tolist(),
                                      "floor":floor,"weight":weight}
    report["diagnostics"]={"null_mse":null,"close_mse":close_mse,"null_close_mse":null_close_mse,
                           "observed_close":float(c.mean()),"profiles":rank}
    save(a.output,report);print(report["fit_counts"],report["diagnostics"],flush=True)
    return out,rank
