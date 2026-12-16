"""Whole-game paired composition probes with optional analogous bank trade."""
from collections import Counter
from copy import deepcopy
from diagnose_dice_variance import dice
from planning_goal_quote import ARMS, FEATURES, menu
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard


def draw(job):
    seed, i, focal, strict = job
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),
                 resource_observers=True)
    g=s.game
    lower=(5,10,16,24,34,46)[(i+focal)%6]
    for _ in range(20000):
        if g.winner is not None:
            return [seed,i,focal,strict,None]
        b,v=s.decision()
        f=v.seat==focal
        before=b.last_offer if f else None
        queued=bool(b.cert_queue) if f else False
        a=b.choose(v)
        if f and v.turn>=lower:
            choices=menu(b,v,a,before,queued)
            if choices:
                goal, offer, bank, feats=choices
                moves=(a,offer,bank)
                memo={}
                for q in s.bots:
                    m=getattr(getattr(q,"bot",q),"model",None)
                    if m is not None:
                        memo[id(m)]=m
                tapes=[(seed*4+focal)*32+2*j for j in range(2)]
                def run(move,tape):
                    branch=deepcopy(s,dict(memo))
                    m=branch.game
                    m.dice=dice(tape)
                    m.rng.seed(tape+1)
                    m.validate(move)
                    branch.advance(move)
                    txn=None
                    settlement=0
                    response=[]
                    goal_spend=False
                    expected_live=False
                    for _ in range(20000):
                        if m.winner is not None:
                            return [m.winner,m.score(focal,True),max(m.score(p,True) for p in range(4) if p!=focal),
                                m.turn,txn,settlement,goal_spend,response,expected_live]
                        bot,w=branch.decision()
                        play=bot.choose(w)
                        if m.turn==v.turn:
                            if m.offer is not None:
                                response.append(play.kind)
                                if play.kind=="confirm" and txn is None:
                                    o=m.offer
                                    assert focal in (o.maker,o.target)
                                    out,got=(o.give,o.take) if focal==o.maker else (o.take,o.give)
                                    txn=[o.target if focal==o.maker else o.maker,out,got]
                                    settlement=sum(got)-sum(out)
                            if w.seat==focal and m.offer is None and (txn is not None or move.kind=="bank"):
                                if goal in w.actions:
                                    expected_live=True
                                if play==goal:
                                    goal_spend=True
                        branch.advance(play)
                    raise RuntimeError("Unfinished paired quote")
                return [seed,i,focal,strict,[v.turn,[goal.kind,goal.args],v.hand,v.scores,list(feats),
                    [[m.kind,m.args,[run(m,t) for t in tapes]] if m else None for m in moves]]]
        s.advance(a)
    raise RuntimeError("Unfinished source game")


def fit(pool,a,r,calibration):
    import numpy as np
    data={(row[0],row[2]):row for row in r.get("labels_raw",[])}
    jobs=[(s+i,i,f,strict) for s,n,strict in calibration.values()
          for i in range(n) for f in range(4) if (s+i,f) not in data]
    for j,x in enumerate(pool.map(draw,jobs,chunksize=2),1):
        data[x[0],x[2]]=x
        if j%48==0:
            r["labels_raw"]=list(data.values())
            save(a.output,r)
            print("Quote rectangle sources",len(data),"/",sum(n*4 for _,n,_ in calibration.values()),flush=True)
    r["labels_raw"]=record=[data[k] for k in sorted(data)]
    train=[]
    held=[]
    games=0
    for seed,i,f,strict,q in record:
        if q is None:
            continue
        arms=q[-1]
        games+=2*sum(bool(m) for m in arms)
        y=np.asarray([[[float(x[0]==f),x[1]-x[2],float(x[4] is not None),x[5],float(x[6])]
                       for x in m[2]] for m in arms[:2]])
        if i%5:
            train.append((q[4],y[1]-y[0]))
        else:
            held.append((seed,strict,q[4],y))
    r["fit_counts"]={"sources":len(record),"fit":len(train),"held":len(held),
                     "unsupported":len(record)-len(train)-len(held),"branch_games":games,
                     "maritime_positions":sum(bool(q and q[-1][2]) for *_,q in record)}
    configs={}
    ranking={}
    if len(train)<70 or len(held)<22:
        r["fit_diagnostics"]={"status":"insufficient_contexts"}
        save(a.output,r);print(r["fit_counts"],flush=True);return configs,ranking
    X=np.asarray([x for x,_ in train])
    Y=np.asarray([y.mean(axis=0) for _,y in train])
    sc=np.maximum(.12,np.sqrt((X*X).mean(axis=0)))
    Z=X/sc
    h=np.asarray([x for _,_,x,_ in held])
    y=np.asarray([y for _,_,_,y in held])
    strict=np.asarray([w for _,w,_,_ in held])
    boards=np.asarray([s for s,*_ in held])
    for goal in (0.,.045,.11):
        for ridge in (.075,.26):
            target=Y[:,0]+.024*Y[:,1]+goal*Y[:,4]
            w=np.linalg.solve(Z.T@Z+ridge*len(Z)*np.eye(len(FEATURES)),Z.T@target)/sc
            pred=h@w
            for floor in (.025,.055,.095):
                n=f"{goal}:{ridge}:{floor}"
                mask=pred>floor
                v=y[mask]
                k=int(mask.sum())
                bb=len(set(boards[mask]))
                trials=k*2
                wins=v[:,:,:,0].sum(axis=(0,2)).astype(int).tolist()
                closes=v[:,:,:,2].sum(axis=(0,2)).astype(int).tolist()
                spent=v[:,:,:,4].sum(axis=(0,2)).astype(int).tolist()
                delta=(v[:,1,:,0]-v[:,0,:,0]).sum(axis=0).astype(int).tolist()
                s=y[mask & strict]
                strict_delta=int((s[:,1,:,0]-s[:,0,:,0]).sum())
                eligible=bool(k>=24 and bb>=15 and (wins[1]-wins[0])/trials>=.04 and min(delta)>0
                    and spent[1]>=spent[0]+5 and closes[1]>=6
                    and (len(s)<8 or strict_delta/(2*len(s))>=-.06))
                ranking[n]={"activation":k,"boards":bb,"trials":trials,"wins":dict(zip(ARMS,wins)),
                    "confirmed":dict(zip(ARMS,closes)),"exact_goal_built":dict(zip(ARMS,spent)),
                    "tape_gains":delta,"strict_delta":strict_delta,"strict_contexts":len(s),"eligible":eligible}
                if eligible:configs[n]={"weights":[round(float(x),8) for x in w],"floor":floor}
    r["fit_diagnostics"]=ranking
    save(a.output,r)
    print(r["fit_counts"],{k:(z["activation"],z["wins"],z["exact_goal_built"]) for k,z in ranking.items()},flush=True)
    return configs,ranking
