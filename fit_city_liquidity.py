"""Fit spending versus preserving the city reserve, including real city timing."""
from collections import Counter
from copy import deepcopy
from diagnose_dice_variance import dice
from planning_city_liquidity import ARMS,FEATURES,BUY,END,eligible,encode
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard


def draw(job):
    seed,i,p,strict,coverage=job
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),
                 resource_observers=True)
    g=s.game
    lower=(6,14,22,30,42,54)[(i+p)%6]
    count=0
    for _ in range(20000):
        if g.winner is not None: return [seed,i,p,strict,count if coverage else None]
        bot,v=s.decision()
        queued=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==p and v.turn>=lower and eligible(bot,v,a,queued):
            if coverage:
                count+=1
            else:
                memo={}
                for q in s.bots:
                    m=getattr(getattr(q,"bot",q),"model",None)
                    if m is not None:memo[id(m)]=m
                first=v.turn
                def play(move,tape):
                    b=deepcopy(s,dict(memo));h=b.game
                    h.dice=dice(tape);h.rng.seed(tape+1)
                    h.validate(move);b.advance(move)
                    city=None;ready=None;pts=None;buys=int(move==BUY)
                    for _ in range(20000):
                        if pts is None and (h.turn>=first+9 or h.winner is not None):
                            pts=h.score(p,True)
                        if h.winner is not None:
                            return [h.winner,h.score(p,True),max(h.score(j,True) for j in range(4) if j!=p),
                                    h.turn,city,ready,pts,buys]
                        k,w=b.decision()
                        m=k.choose(w)
                        if w.seat==p and h.active==p and h.turn<=first+8:
                            if ready is None and any(z.kind=="city" for z in w.actions):ready=h.turn-first
                            if m.kind=="city" and city is None:city=h.turn-first
                            if m.kind=="buy":buys+=1
                        b.advance(m)
                    raise RuntimeError("Unfinished matched game")
                seeds=[(seed*4+p)*32+2*j for j in range(2)]
                return [seed,i,p,strict,[first,v.hand,list(encode(v)),
                         [[play(a,t),play(END,t)] for t in seeds]]]
        s.advance(a)
    raise RuntimeError("Unfinished source game")


def fit(pool,a,r,calibration):
    import numpy as np
    if "coverage_raw" not in r:
        cov=[(15609000+i,i,p,False,True) for i in range(40) for p in range(4)]
        r["coverage_raw"]=list(pool.map(draw,cov,chunksize=3))
        r["coverage"]={"sources":len(cov),"with_opportunity":sum(q[-1]>0 for q in r["coverage_raw"]),
                       "opportunity_count":sum(q[-1] for q in r["coverage_raw"])}
        save(a.output,r);print("Coverage only, no result labels",r["coverage"],flush=True)
    data={(q[0],q[2]):q for q in r.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict,False) for s,n,strict in calibration.values()
           for i in range(n) for p in range(4) if (s+i,p) not in data]
    for j,q in enumerate(pool.map(draw,jobs,chunksize=2),1):
        data[q[0],q[2]]=q
        if j%48==0:
            r["labels_raw"]=list(data.values())
            save(a.output,r);print("City liquidity sources",len(data),flush=True)
    r["labels_raw"]=records=[data[t] for t in sorted(data)]
    train=[];held=[]
    for seed,i,p,strict,q in records:
        if q is None:continue
        _,_,xx,tapes=q
        y=np.array([[(m[0]==p),m[1]-m[2],m[4] is not None,m[5] is not None,m[6],m[7]]
                    for row in tapes for m in row],dtype=float).reshape(2,2,6)
        if i%5:train.append((xx,(y[:,1]-y[:,0]).mean(axis=0)))
        else:held.append((seed,strict,xx,y))
    r["fit_counts"]={"sources":len(records),"fit":len(train),"held":len(held),
         "unsupported":len(records)-len(train)-len(held),"branch_games":4*(len(train)+len(held))}
    configs={};rank={}
    if len(train)<100 or len(held)<30:
        r["fit_diagnostics"]={"status":"insufficient_contexts"}
        save(a.output,r);print(r["fit_counts"],flush=True);return configs,rank
    X,Y=map(np.asarray,zip(*train))
    scale=np.maximum(.12,np.sqrt((X*X).mean(axis=0)));Z=X/scale
    h=np.asarray([x for _,_,x,_ in held])
    y=np.asarray([y for _,_,_,y in held])
    strict=np.asarray([s for _,s,*_ in held])
    boards=np.asarray([seed for seed,*_ in held])
    for influence in (0.,.036,.075):
        for ridge in (.07,.24,.6):
            target=Y[:,0]+.025*Y[:,1]+influence*Y[:,2]+.02*Y[:,4]
            w=np.linalg.solve(Z.T@Z+ridge*len(Z)*np.eye(len(FEATURES)),Z.T@target)/scale
            for floor in (.025,.05,.09):
                name=f"{influence}:{ridge}:{floor}"
                mask=h@w>floor;k=int(mask.sum());z=y[mask]
                n=len(set(boards[mask]))
                stats=z.sum(axis=(0,1)).astype(int)
                win=(z[:, :,1,0]-z[:,:,0,0]).sum(axis=0).astype(int).tolist()
                sy=y[mask&strict]
                sw=int((sy[:,:,1,0]-sy[:,:,0,0]).sum())
                ok=bool(k>=24 and n>=15 and sum(win)/(2*k)>=.04 and min(win)>0 and
                   stats[1,2]>=stats[0,2]+6 and stats[1,4]>=stats[0,4] and
                   (len(sy)<8 or sw/(2*len(sy))>=-.07))
                rank[name]={"activation":k,"boards":n,"wins":dict(zip(ARMS,stats[:,0].tolist())),
                    "actual_city":dict(zip(ARMS,stats[:,2].tolist())),"actual_early_points":dict(zip(ARMS,stats[:,4].tolist())),
                    "tape_win_gains":win,"strict_effect":sw,"strict_contexts":len(sy),"eligible":ok}
                if ok:configs[name]={"weights":[round(float(j),8) for j in w],"floor":floor}
    r["fit_diagnostics"]=rank
    save(a.output,r)
    print(r["fit_counts"],{k:(v["activation"],v["wins"],v["actual_city"]) for k,v in rank.items()},flush=True)
    return configs,rank
