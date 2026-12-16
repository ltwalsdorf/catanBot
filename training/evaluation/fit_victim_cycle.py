"""Paired four-turn labels from actual construction, not hidden affordability."""
from collections import Counter
from copy import deepcopy
from random import Random
from diagnose_dice_variance import dice
from planning_victim_cycle import menu,FEATURES
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

def draw(job):
    seed,i,p,strict=job
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    lower=(8,16,25,34,44,54)[(i+p)%6]
    rng=Random(seed*4+p)
    for _ in range(15000):
        g=s.game
        if g.winner is not None:return [seed,i,p,strict,None]
        bot,v=s.decision()
        pending=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==p and v.turn>=lower:
            choices=menu(bot,v,a,pending)
            if choices:
                b,x=rng.choice(choices)
                memo={}
                for t in s.bots:
                    model=getattr(getattr(t,"bot",t),"model",None)
                    if model is not None:memo[id(model)]=model
                turn=g.turn
                tape_base=((seed*4+p)*256+turn)*16
                def branch(move,k):
                    t=deepcopy(s,dict(memo));m=t.game
                    # Both choices use the same uniform steal draw and future
                    # dice sequence; later chance events can diverge naturally.
                    m.rng.seed(tape_base+2*k)
                    m.dice=dice(tape_base+2*k+1)
                    t.advance(move)
                    stolen=next(e.data[-1] for e in reversed(m.events) if e.kind=="stolen_resource")
                    built=[[0,0,0] for _ in range(4)]
                    for _ in range(1200):
                        if m.winner is not None or m.turn>=turn+4:
                            return [stolen,built,m.winner]
                        c,o=t.decision();n=c.choose(o)
                        col={"settlement":0,"city":1,"buy":2}.get(n.kind)
                        if col is not None:built[m.actor][col]+=1
                        t.advance(n)
                    raise RuntimeError("Unfinished construction-cycle label")
                old=[branch(a,k) for k in range(5)]
                new=[branch(b,k) for k in range(5)]
                return [seed,i,p,strict,[turn,[a.kind,a.args],[b.kind,b.args],list(v.scores),
                    [round(y,8) for y in x],old,new,len(choices)]]
        s.advance(a)
    raise RuntimeError("Unfinished source game")

def targets(scores,seat,run):
    _,build,winner=run
    rival_top=max(n for k,n in enumerate(scores) if k!=seat)
    def construction(k):
        settle,city,dev=build[k]
        return settle*1.05+city+dev*.23
    home=construction(seat)
    other=sum((.32+.28*(scores[k]/max(1,rival_top))**3)*construction(k)
              for k in range(4) if k!=seat)
    win=(1 if winner==seat else -.5) if winner is not None else 0
    return np.array((home-other+win*.65,home,other,win))

def fit(pool,a,report,calibration):
    rows={(r[0],r[2]):r for r in report.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)
          if (s+i,p) not in rows]
    for j,r in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[r[0],r[2]]=r
        if j%80==0:
            report["labels_raw"]=[rows[k] for k in sorted(rows)]
            save(a.output,report)
            print("Victim cycle source games",len(rows),flush=True)
    report["labels_raw"]=[rows[k] for k in sorted(rows)]
    def atoms(held):
        out=[]
        for seed,i,p,strict,row in rows.values():
            if row is None or (i%4==0)!=held:continue
            turn,old,new,scores,x,base,trial,_=row
            d=np.array([targets(scores,p,b)-targets(scores,p,a) for a,b in zip(base,trial)])
            out.append((x,d.mean(axis=0),d[:2].mean(axis=0),d[2:].mean(axis=0),seed,strict))
        return out
    training,held=atoms(False),atoms(True)
    support=(8,4,2) if a.smoke else (220,64,18)
    report["fit_counts"]={"sources":len(rows),"train":len(training),"held":len(held),"tapes":5,
        "held_boards":len({r[4] for r in held}),"label":"actual settlement, city and development purchases over remaining own turn and next three opponents"}
    if len(training)<support[0] or len(held)<support[1]:
        save(a.output,report)
        return {},{}
    x,y,_,_,_,_=(np.asarray(t) for t in zip(*training))
    h,g,g1,g2,boards,strict=(np.asarray(t) for t in zip(*held))
    denom=np.maximum(.08,np.sqrt(np.mean(x*x,axis=0)))
    A=x/denom
    ref=float(np.mean(g[:,0]**2))
    rankings={};out={}
    for family,objective in (("relative",y[:,0]),("own-first",y[:,0]+.30*y[:,1]),("rival-first",y[:,0]-.30*y[:,2])):
        for reg in (.085,.25):
            w=np.linalg.solve(A.T@A+reg*len(A)*np.eye(len(FEATURES)),A.T@objective)/denom
            for floor in (.025,.06,.105):
                scores=h@w
                chosen=scores>floor
                n=int(chosen.sum())
                bcount=len(set(boards[chosen]))
                eff=g[chosen].mean(axis=0) if n else np.zeros(4)
                split=[float(a[chosen,0].mean()) if n else 0. for a in (g1,g2)]
                conservative=g[chosen & strict,0]
                gain=float(eff[0]);loss=float(np.mean((scores-g[:,0])**2))
                approved=(n>=support[2] and bcount>=support[2]*.66 and min(split)>.012 and
                          gain>.044 and eff[1]>=-.035 and eff[3]>=-.025 and loss<ref-.001 and
                          (len(conservative)<8 or conservative.mean()>=-.045))
                name=f"{family}:{reg}:{floor}"
                rankings[name]={"exposed":n,"exposed_boards":bcount,"construction_gain":gain,"splits":split,
                    "own_builds_gain":float(eff[1]),"rival_builds_gain":float(eff[2]),
                    "short_winner_gain":float(eff[3]),"strict_exposed":len(conservative),
                    "strict_construction_gain":float(conservative.mean()) if len(conservative) else None,
                    "mse":loss,"eligible":bool(approved)}
                if approved:out[name]={"weights":np.round(w,8).tolist(),"floor":floor}
    report["diagnostics"]={"null_mse":ref,"profiles":rankings}
    save(a.output,report)
    print(report["fit_counts"],report["diagnostics"],flush=True)
    return out,rankings
