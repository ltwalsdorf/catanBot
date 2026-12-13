"""Whole-game paired quotes with exact recipient and price controls."""
from collections import Counter
from copy import deepcopy
from diagnose_dice_variance import dice
from planning_joint_quote import ARMS, FEATURES, rectangle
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
            choices=rectangle(b,v,a,before,queued)
            if choices:
                goal, rows=choices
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
                    for _ in range(20000):
                        if m.winner is not None:
                            return [m.winner,m.score(focal,True),max(m.score(p,True) for p in range(4) if p!=focal),
                                m.turn,txn,settlement,goal_spend,response]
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
                            if txn is not None and play.kind==goal and w.seat==focal and not m.offer:
                                goal_spend=True
                        branch.advance(play)
                    raise RuntimeError("Unfinished paired quote")
                return [seed,i,focal,strict,[v.turn,goal,v.hand,v.scores,
                    [[m.args,list(x),[run(m,t) for t in tapes]] for m,x in rows]]]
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
    for seed,i,f,strict,q in record:
        if q is None:
            continue
        arms=q[-1]
        changes=np.asarray([m[1] for m in arms])
        labels=np.asarray([[[float(x[0]==f),x[1]-x[2],float(x[4] is not None),x[5],float(x[6])]
                       for x in m[2]] for m in arms])
        if i%5:
            train.append((changes[1:],labels[1:]-labels[0]))
        else:
            held.append((seed,f,strict,changes,labels))
    r["fit_counts"]={"sources":len(record),"fit":len(train),"held":len(held),
                     "unsupported":len(record)-len(train)-len(held),
                     "branch_games":8*(len(train)+len(held))}
    configs={}
    ranking={}
    if len(train)<72 or len(held)<22:
        r["fit_diagnostics"]={"status":"insufficient_contexts"}
        save(a.output,r);return configs,ranking
    X=np.concatenate([x for x,_ in train])
    Y=np.concatenate([y.mean(axis=1) for _,y in train])
    sc=np.maximum(.12,np.sqrt((X*X).mean(axis=0)))
    Z=X/sc
    h=np.asarray([x for _,_,_,x,_ in held])
    y=np.asarray([y for _,_,_,_,y in held])
    strict=np.asarray([w for _,_,w,_,_ in held])
    boards=np.asarray([s for s,*_ in held])
    for econ in (0.,.024,.056):
        for ridge in (.075,.26):
            target=Y[:,0]+.024*Y[:,1]+econ*(Y[:,3]+.5*Y[:,4])
            w=np.linalg.solve(Z.T@Z+ridge*len(Z)*np.eye(len(FEATURES)),Z.T@target)/sc
            pred=h@w
            for floor in (.025,.06,.10):
                n=f"{econ}:{ridge}:{floor}"
                mask=pred[:,3]>np.maximum(floor,np.maximum(pred[:,1],pred[:,2]))
                k=int(mask.sum())
                bb=len(set(boards[mask]))
                v=y[mask]
                trials=k*2
                finish=[int(v[:,j,:,0].sum()) for j in range(4)]
                closures=[int(v[:,j,:,2].sum()) for j in range(4)]
                cards=[int(v[:,j,:,3].sum()) for j in range(4)]
                funded=[int(v[:,j,:,4].sum()) for j in range(4)]
                tape_gains=[int((v[:,3,t,0]-v[:,0,t,0]).sum()) for t in range(2)]
                q=y[mask & strict]
                strict_delta=int((q[:,3,:,0]-q[:,0,:,0]).sum())
                pass_=bool(k>=22 and bb>=14 and trials>0 and (finish[3]-finish[0])/trials>=.04
                    and finish[3]>max(finish[1:3]) and min(tape_gains)>0
                    and cards[3]>cards[0] and funded[3]>=funded[0] and closures[3]>=5
                    and (len(q)<8 or strict_delta/(2*len(q))>=-.07))
                ranking[n]={"activation":k,"boards":bb,"trials":trials,"wins":dict(zip(ARMS,finish)),
                    "closures":dict(zip(ARMS,closures)),"realized_net_cards":dict(zip(ARMS,cards)),
                    "actual_goal_spent":dict(zip(ARMS,funded)),"tape_gains":tape_gains,
                    "strict_delta":strict_delta,"strict_contexts":len(q),"eligible":pass_}
                if pass_:
                    configs[n]={"weights":[round(float(x),8) for x in w],"floor":floor}
    r["fit_diagnostics"]=ranking
    save(a.output,r)
    print(r["fit_counts"],{k:(z["activation"],z["wins"]) for k,z in ranking.items()},flush=True)
    return configs,ranking
