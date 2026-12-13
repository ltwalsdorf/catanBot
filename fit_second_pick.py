"""Fit second placements using matched dice through the winner, not setup proxies."""
from collections import Counter
from copy import deepcopy
from random import Random
import numpy as np
from diagnose_dice_variance import dice
from planning_second_pick import DIMENSIONS,options
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard


def collect(job):
    seed,i,p,strict=job
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    for _ in range(40):
        bot,v=s.decision();a=bot.choose(v)
        if v.seat==p and v.phase=="setup_settlement" and s.game.setup>=4:
            rows=options(bot,v,a)
            if not rows:return [seed,i,p,strict,None]
            if i%4==0:b,x=rows[0]
            elif i%4==1:b,x=max(rows,key=lambda r:r[1][14]+.65*r[1][16])
            elif i%4==2:b,x=max(rows,key=lambda r:r[1][7]+.6*r[1][10]+.9*r[1][12])
            else:b,x=Random(seed*4+p+311).choice(rows)
            memo={}
            for bot0 in s.bots:
                model=getattr(getattr(bot0,"bot",bot0),"model",None)
                if model is not None:memo[id(model)]=model
            first=next(i for i,b in enumerate(v.buildings) if b and b[0]==p)
            def run(move,k):
                q=deepcopy(s,dict(memo));g=q.game
                tape=((seed*4+p)*32)+2*k
                g.dice=dice(tape);g.rng.seed(tape+1)
                q.advance(move)
                early=None
                for _ in range(20000):
                    if early is None and (g.turn>=24 or g.winner is not None):
                        early=(g.score(p,True),sum(x[1] for x in g.buildings if x and x[0]==p),g.roads.count(p))
                    if g.winner is not None:
                        assert early is not None
                        return [g.winner,g.score(p,True),max(g.score(r,True) for r in range(4) if r!=p),g.turn,*early]
                    bot0,w=q.decision();q.advance(bot0.choose(w))
                raise RuntimeError("Unfinished second-placement branch")
            data=[[run(a,k),run(b,k)] for k in range(3)]
            return [seed,i,p,strict,[first,a.args[0],b.args[0],list(x),data,len(rows)]]
        s.advance(a)
    raise RuntimeError("Second placement not found")


def fit(pool,a,report,calibration):
    data={(r[0],r[2]):r for r in report.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)
          if (s+i,p) not in data]
    for j,r in enumerate(pool.map(collect,jobs,chunksize=2),1):
        data[(r[0],r[2])]=r
        if j%64==0:
            report["labels_raw"]=list(data.values());save(a.output,report)
            print("Second-pick source positions",len(data),"of",sum(4*n for _,n,_ in calibration.values()),flush=True)
    report["labels_raw"]=[data[k] for k in sorted(data)]
    def position(held):
        out=[]
        for seed,i,p,strict,r in report["labels_raw"]:
            if not r or (i%5==0)!=held:continue
            q=[]
            for z,w in r[4]:
                win=int(w[0]==p)-int(z[0]==p)
                margin=(w[1]-w[2])-(z[1]-z[2])
                q.append([win,win+.030*margin,w[4]-z[4],w[5]-z[5],margin])
            m=np.asarray(q)
            out.append((r[3],m.mean(axis=0),m[0],m[1:].mean(axis=0),seed,strict,p))
        return out
    tr,ho=position(False),position(True)
    report["fit_counts"]=dict(sources=len(data),train=len(tr),held=len(ho),held_boards=len({r[4] for r in ho}),tapes=3,
                            changed_terminal_tapes=sum(isinstance(r,list) and len(r)>0 and sum(x[0]!=y[0] for x,y in r[4]) or 0
                                                       for *_,r in report["labels_raw"]),
                            label="winner, final point margin, first 24-turn points and permanent buildings")
    configs={};ranking={}
    if len(tr)<(6 if a.smoke else 220) or len(ho)<(4 if a.smoke else 54):
        report["diagnostics"]={"status":"insufficient_support"}
        save(a.output,report)
        return configs,ranking
    x,y,*_=(np.asarray(t) for t in zip(*tr))
    h,g,g1,g2,boards,strict,seats=(np.asarray(t) for t in zip(*ho))
    rms=np.maximum(.12,np.sqrt(np.mean(x*x,axis=0)))
    X=x/rms
    null=float(np.mean(g[:,1]**2))
    for name,fit_target in (("wins",y[:,0]),("terminal",y[:,1]),("hybrid",.85*y[:,1]+.045*y[:,2]+.05*y[:,3])):
        for ridge in (.085,.22,.53):
            w=np.linalg.solve(X.T@X+ridge*len(X)*np.eye(len(DIMENSIONS)),X.T@fit_target)/rms
            prediction=h@w
            mse=float(np.mean((prediction-g[:,1])**2))
            for f in (.04,.075,.125):
                mask=prediction>f
                n=int(mask.sum())
                board_n=len(set(boards[mask]))
                effect=g[mask].mean(axis=0) if n else np.zeros(5)
                spl=[float(x[mask,1].mean()) if n else 0 for x in (g1,g2)]
                sc=g[mask & strict,:]
                ok=(n>=(2 if a.smoke else 18) and board_n>=(2 if a.smoke else 12) and
                    effect[0]>=.035 and effect[1]>.055 and min(spl)>0 and mse<null-.0015 and
                    (len(sc)<8 or sc[:,1].mean()>=-.07))
                k=f"{name}:{ridge}:{f}"
                ranking[k]=dict(exposed=n,boards=board_n,payback_gain=float(effect[1]),win_gain=float(effect[0]),
                    early_points=float(effect[2]),early_builds=float(effect[3]),margin=float(effect[4]),
                    splits=spl,mse=mse,eligible=bool(ok),seats=dict(Counter(map(int,seats[mask]))))
                if ok:configs[k]={"weights":np.round(w,8).tolist(),"floor":f}
    report["diagnostics"]=dict(null_mse=null,profiles=ranking)
    save(a.output,report)
    print(report["fit_counts"],{k:(v["exposed"],v["win_gain"],v["eligible"]) for k,v in ranking.items()},flush=True)
    return configs,ranking
