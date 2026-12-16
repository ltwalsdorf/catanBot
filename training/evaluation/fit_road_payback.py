"""Fit exact two-lap road opportunity costs from real engine continuations."""
from copy import deepcopy
from random import Random
from collections import Counter
from diagnose_dice_variance import dice
from planning_road_payback import menu,FEATURES
from planning_v2 import production
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

def draw(job):
    seed,i,p,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    cutoff=(7,12,22,31,48,56)[(i+p)%6]
    rng=Random(seed*4+p)
    for _ in range(15000):
        g=sim.game
        if g.winner is not None or g.turn>120:return [seed,i,p,strict,None]
        bot,v=sim.decision()
        pending=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==p and v.turn>=cutoff:
            options=menu(bot,v,a,pending)
            if options:
                options=list(options)
                choices = options if len(options)==1 else [rng.choice(options)]
                memo={}
                for b in sim.bots:
                    model=getattr(getattr(b,"bot",b),"model",None)
                    if model is not None:memo[id(model)]=model
                turn=g.turn
                tape_base=((seed*4+p)*256+turn)*16
                def branch(move,k):
                    s=deepcopy(sim,dict(memo));m=s.game
                    m.dice=dice(tape_base+2*k)
                    m.rng.seed(tape_base+2*k+1)
                    ref=tuple(m.score(u,True) for u in range(4))
                    s.advance(move)
                    for _ in range(1500):
                        if m.winner is not None or m.turn>=turn+8:
                            own=m.score(p,True)-ref[p]
                            rivals=sum(m.score(u,True)-ref[u] for u in range(4) if u!=p)/3
                            rates=production(m.board,tuple(m.buildings),None)[p]
                            dev=len(m.players[p].development)
                            cards=tuple(m.players[p].cards)
                            houses=sum(b[1] for b in m.buildings if b and b[0]==p)
                            roads=m.roads.count(p)
                            return [own,rivals,round(sum(rates),7),houses,dev,list(cards),roads,m.winner]
                        q,w=s.decision();s.advance(q.choose(w))
                    raise RuntimeError("Unfinished road payback label")
                old=[branch(a,k) for k in range(5)]
                ans=[[[b.kind,b.args],[round(q,8) for q in x],[branch(b,k) for k in range(5)]]
                     for b,x in choices]
                return [seed,i,p,strict,[turn,[a.kind,a.args],old,ans,len(options)]]
        sim.advance(a)
    raise RuntimeError("Unfinished road payback source")

def twice(a,b,p):
    avp,ar,ay,ah,adev,ac,aro,aw=a; bvp,br,by,bh,bdev,bc,bro,bw=b
    win=lambda w: int(w==p)-.45*int(w is not None and w!=p)
    home=(bvp-avp)+.30*(by-ay)+.10*(bh-ah)+.07*(bdev-adev)
    hold=.035*sum(min(y,4)-min(x,4) for x,y in zip(ac,bc))
    return (home-.38*(br-ar)+hold+.60*(win(bw)-win(aw)),home,bvp-avp,br-ar,hold,bh-ah)

def fit(pool,a,report,calibration):
    rows={(r[0],r[2]):r for r in report.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)
          if (s+i,p) not in rows]
    for j,r in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[r[0],r[2]]=r
        if j%80==0:
            report["labels_raw"]=[rows[k] for k in sorted(rows)]
            save(a.output,report)
            print("Road payback source games",len(rows),flush=True)
    report["labels_raw"]=[rows[k] for k in sorted(rows)]
    def atoms(held):
        out=[]
        for seed,i,p,strict,row in rows.values():
            if row is None or (i%4==0)!=held:continue
            turn,move,base,others,_=row
            for b,x,trial in others:
                diff=np.array([twice(q,w,p) for q,w in zip(base,trial)])
                out.append((x,diff.mean(axis=0),diff[:2].mean(axis=0),diff[2:].mean(axis=0),seed,strict,b[0]))
        return out
    tr,ho=atoms(False),atoms(True)
    support=(8,4,2) if a.smoke else (200,55,19)
    report["fit_counts"]={"sources":len(rows),"train":len(tr),"held":len(ho),"tapes":5,
        "held_boards":len({x[4] for x in ho}),"alternatives":dict(Counter(x[6] for x in [*tr,*ho])),
        "label":"two laps of realized construction, VP, production and retained hand"}
    if len(tr)<support[0] or len(ho)<support[1]:
        save(a.output,report)
        return {},{}
    x,y,*_=(np.asarray(t) for t in zip(*tr))
    h,g,g1,g2,boards,strict,kind=(np.asarray(t) for t in zip(*ho))
    rms=np.maximum(.16,np.sqrt(np.mean(x*x,axis=0)))
    A=x/rms
    ref=float(np.mean(g[:,0]**2))
    rank={};out={}
    for name,targets in (("balanced",y[:,0]),("construction",.40*y[:,0]+.60*y[:,1]),
                         ("point-pressure",.50*y[:,0]+.50*(y[:,2]-.5*y[:,3]))):
        for reg in (.12,.32):
            w=np.linalg.solve(A.T@A+reg*len(A)*np.eye(len(FEATURES)),A.T@targets)/rms
            pred=h@w
            for floor in (.035,.065,.115):
                mask=pred>floor
                n=int(mask.sum()); bcount=len(set(boards[mask]))
                values=g[mask].mean(axis=0) if n else np.zeros(y.shape[1])
                parts=[float(a[mask,0].mean()) if n else 0. for a in (g1,g2)]
                conservative=g[mask & strict,0]
                mse=float(np.mean((pred-g[:,0])**2))
                ok=(n>=support[2] and bcount>=support[2]*.70 and min(parts)>.014 and values[0]>.055
                    and values[1]>.025 and values[2]>=0 and mse<ref-.0012 and
                    (len(conservative)<8 or conservative.mean()>-.045))
                k=f"{name}:{reg}:{floor}"
                rank[k]={"exposed":n,"exposed_boards":bcount,"payback_gain":float(values[0]),
                    "own_development_gain":float(values[1]),"own_vp_gain":float(values[2]),
                    "rival_vp_gain":float(values[3]),"hand_gain":float(values[4]),
                    "own_structure_gain":float(values[5]),"splits":parts,
                    "strict_exposed":len(conservative),"strict_gain":float(conservative.mean()) if len(conservative) else None,
                    "overrides":dict(Counter(kind[mask])),"mse":mse,"eligible":bool(ok)}
                if ok:out[k]={"weights":np.round(w,8).tolist(),"floor":floor}
    report["diagnostics"]={"null_mse":ref,"profiles":rank}
    save(a.output,report)
    print(report["fit_counts"],report["diagnostics"],flush=True)
    return out,rank
