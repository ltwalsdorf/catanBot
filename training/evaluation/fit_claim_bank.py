"""Observe which player actually claims or blocks the same declared site."""
from collections import Counter
from copy import deepcopy
from random import Random
import numpy as np

from board import NEIGHBORS
from diagnose_dice_variance import dice
from planning_claim_bank import options,FEATURES
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard


def source(job):
    seed,i,p,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    cutoff=(6,8,14,18,26,34)[(i+p)%6]
    for _ in range(15000):
        g=sim.game
        if g.winner is not None or g.turn>64:return [seed,i,p,strict,None]
        bot,v=sim.decision()
        pending=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==p and v.turn>=cutoff:
            rows=options(bot,v,a,pending)
            if rows:
                # First legal ranked exchange; a fixed randomized tie variation
                # across boards gives the regularized regression price diversity.
                rng=Random((seed*4+p)*12731)
                b,site,dist,threat,neighbour,x=rows[0] if i%3 else rng.choice(rows[:2])
                turn=g.turn
                memo={}
                for player in sim.bots:
                    model=getattr(getattr(player,"bot",player),"model",None)
                    if model is not None:memo[id(model)]=model
                def trial(move,k):
                    t=deepcopy(sim,dict(memo));m=t.game
                    cd=((seed*4+p)*256+turn)*16+2*k
                    m.dice=dice(cd);m.rng.seed(cd+1)
                    points=m.score(p,True)
                    funded=None
                    result=None
                    elsewhere=[]
                    opponent_elsewhere=[]
                    t.advance(move)
                    for _ in range(1600):
                        if m.winner is not None or m.turn>=turn+12:
                            return [result,funded,elsewhere,opponent_elsewhere,m.score(p,True)-points,m.winner]
                        bot,w=t.decision()
                        if w.seat==p and funded is None and any(a.kind=="settlement" and a.args[0]==site for a in w.actions):
                            funded=m.turn-turn
                        move=bot.choose(w)
                        if move.kind=="settlement":
                            new=move.args[0]
                            if result is None and (new==site or new in NEIGHBORS[site]):
                                result=[m.turn-turn,w.seat,new,"claim" if new==site else "block"]
                            if new!=site:
                                (elsewhere if w.seat==p else opponent_elsewhere).append([m.turn-turn,w.seat,new])
                        t.advance(move)
                    raise RuntimeError("Unfinished common claim branch")
                tapes=[[trial(a,k),trial(b,k)] for k in range(4)]
                return [seed,i,p,strict,[turn,site,dist,threat,neighbour,[a.kind,a.args],[b.kind,b.args],list(x),tapes,len(rows)]]
        sim.advance(a)
    raise RuntimeError("Unfinished source")


def value(y,p):
    target,funded,own,other,points,winner=y
    claim=float(bool(target and target[1]==p and target[-1]=="claim"))
    lost=float(bool(target and target[1]!=p))
    fund=float(funded is not None)
    portfolio=claim+len(own)
    overall=.86*claim-.28*lost+.17*fund+.32*len(own)+.40*points+.50*(winner==p)-.18*(winner is not None and winner!=p)
    return np.array([overall,claim,lost,fund,portfolio,float(points)])


def fit(pool,a,report,calibration):
    data={(r[0],r[2]):r for r in report.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)
          if (s+i,p) not in data]
    assert all(0<=i<n for s,n,z in calibration.values() for i in range(n))
    for j,row in enumerate(pool.map(source,jobs,chunksize=2),1):
        data[(row[0],row[2])]=row
        if j%96==0:
            report["labels_raw"]=list(data.values());save(a.output,report)
            print("Common claim sources",len(data),"of",sum(n*4 for _,n,_ in calibration.values()),flush=True)
    report["labels_raw"]=[data[k] for k in sorted(data)]
    def group(held):
        out=[]
        for seed,i,p,strict,row in report["labels_raw"]:
            if row is None or (i%4==0)!=held:continue
            d=np.array([value(y,p)-value(x,p) for x,y in row[8]])
            out.append((row[7],d.mean(axis=0),d[:2].mean(axis=0),d[2:].mean(axis=0),seed,strict,row[5][0]))
        return out
    tr,ho=group(False),group(True)
    report["fit_counts"]=dict(sources=len(data),train=len(tr),held=len(ho),held_boards=len({x[4] for x in ho}),
        tapes=4,source_anchors=dict(Counter(x[-1] for x in (*tr,*ho))),
        label="same site claim, adjacent sale-free block, funded opportunity, other realized settlements and points over three own-turn laps")
    configs={};rank={}
    if len(tr)<(6 if a.smoke else 82) or len(ho)<(4 if a.smoke else 25):
        report["diagnostics"]={"status":"insufficient_support"}
        save(a.output,report)
        print(report["fit_counts"],flush=True)
        return configs,rank
    x,y,*_=(np.asarray(v) for v in zip(*tr))
    h,g,early,late,boards,strict,kind=(np.asarray(v) for v in zip(*ho))
    rms=np.maximum(.20,np.sqrt(np.mean(x*x,axis=0)))
    q=x/rms
    base_err=float(np.mean(g[:,0]**2))
    for metric,y1 in (("utility",y[:,0]),("claim",.74*y[:,0]+.26*(y[:,1]-.28*y[:,2]))):
        for reg in (.11,.30):
            w=np.linalg.solve(q.T@q+reg*len(q)*np.eye(len(FEATURES)),q.T@y1)/rms
            pred=h@w
            mse=float(np.mean((pred-g[:,0])**2))
            for floor in (.035,.07,.12):
                selected=pred>floor
                n=int(selected.sum());board_count=len(set(boards[selected]))
                d=g[selected].mean(axis=0) if n else np.zeros(6)
                split=[float(s[selected,0].mean()) if n else 0 for s in (early,late)]
                scomp=g[selected & strict,0]
                ok=(n>=(3 if a.smoke else 10) and board_count>=(2 if a.smoke else 8) and d[0]>.065 and
                    d[1]>.015 and d[4]>0 and min(split)>0 and mse<base_err-.0005
                    and (len(scomp)<6 or float(scomp.mean())>=-.045))
                k=f"{metric}:{reg}:{floor}"
                rank[k]=dict(exposed=n,boards=board_count,payback_gain=float(d[0]),common_claim_gain=float(d[1]),
                    blocked_delta=float(d[2]),funded_delta=float(d[3]),actual_settlements_delta=float(d[4]),
                    points_delta=float(d[5]),splits=split,mse=mse,eligible=bool(ok),
                    anchor_actions=dict(Counter(kind[selected])))
                if ok:configs[k]={"weights":np.round(w,8).tolist(),"floor":floor}
    report["diagnostics"]=dict(null_mse=base_err,profiles=rank)
    save(a.output,report)
    print(report["fit_counts"],{k:(v["exposed"],v["payback_gain"],v["common_claim_gain"]) for k,v in rank.items()},flush=True)
    return configs,rank
