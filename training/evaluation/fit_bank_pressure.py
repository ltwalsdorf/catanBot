"""Fit effects of withdrawing and returning resources in a shared finite bank."""
from collections import Counter
from copy import deepcopy
from diagnose_dice_variance import dice
from planning_bank_pressure import menu,FEATURES
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

HEADS={"early":(.16,.37),"blend":(.20,.22),"terminal":(.24,.065)}
FLOORS=(.035,.070,.115)

def draw(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),
                   resource_observers=True)
    g=sim.game
    start=(14,22,30,39)[(i+focal)%4]
    for _ in range(20000):
        if g.winner is not None:return [seed,i,focal,strict,None]
        bot,v=sim.decision()
        lock=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==focal and v.turn>=start and a.kind in ("bank","plenty"):
            choices=menu(bot,v,a,lock)
            if choices:
                mode=(i+2*focal)%4
                if mode in (0,1):b,x=max(choices,key=lambda q:(q[1][2]+.60*q[1][3]+.35*q[1][4],q[1][1]))
                elif mode==2:b,x=max(choices,key=lambda q:(q[1][1],q[1][2]))
                else:b,x=choices[(seed+focal)%len(choices)]
                turn=g.turn
                memo={}
                for t in sim.bots:
                    t=getattr(t,"bot",t)
                    model=getattr(t,"model",None)
                    if model is not None:memo[id(model)]=model
                tapes=[(seed*4+focal)^z^turn for z in (0x94F352C,0x38AF14F)]
                weights=tuple(.45+.06*max(0,s-4) for s in v.scores)
                start_points=g.score(focal,True)
                def branch(action,tape):
                    future=deepcopy(sim,dict(memo));m=future.game
                    m.dice=dice(tape)
                    future.advance(action)
                    near=None;receipts=[]
                    for _ in range(20000):
                        if near is None and (m.turn>=turn+4 or m.winner is not None):
                            near=m.score(focal,True)-start_points
                        if m.winner is not None:
                            income=0.
                            for delta,by_seat in receipts:
                                income+=(by_seat[focal]-sum(n*weights[p] for p,n in enumerate(by_seat) if p!=focal))/(.8+.2*delta)
                            return [int(m.winner==focal),m.score(focal,True)-max(m.score(p,True)
                                for p in range(4) if p!=focal),income,near,receipts]
                        k,w=future.decision();choice=k.choose(w)
                        start_events=len(m.events)
                        future.advance(choice)
                        if choice.kind=="roll" and turn<m.turn<=turn+4:
                            bucket=[0]*4
                            for e in m.events[start_events:]:
                                if e.kind=="gain":bucket[e.data[0]]+=sum(e.data[1])
                            receipts.append([m.turn-turn,bucket])
                    raise RuntimeError("Unfinished bank pressure comparison")
                old=[branch(a,t) for t in tapes];new=[branch(b,t) for t in tapes]
                return [seed,i,focal,strict,[turn,[a.kind,a.args],[b.kind,b.args],x,old,new,tapes]]
        sim.advance(a)
    raise RuntimeError("Unfinished bank pressure source")

def realized(rows):
    summary={}
    for name,held in (("fit",False),("held",True)):
        cases=[r[4] for r in rows if r[4] and (r[1]%4==0)==held]
        result={}
        for k,arm in ((4,"anchor"),(5,"alternative")):
            tapes=[t for c in cases for t in c[k]]
            result[arm]={"tapes":len(tapes),"wins":sum(x[0] for x in tapes),
                         "mean_relative_production":sum(x[2] for x in tapes)/max(1,len(tapes))}
        summary[name]={"contexts":len(cases),"anchors":dict(Counter(c[1][0] for c in cases)),**result}
    return summary

def fit(pool,a,report,calibration):
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)]
    old=report.get("counterfactual_raw",[])
    seen={(r[0],r[2]) for r in old}
    for j,r in enumerate(pool.map(draw,(t for t in jobs if (t[0],t[2]) not in seen),chunksize=2),1):
        old.append(r)
        if j%64==0:
            report["counterfactual_raw"]=old;save(a.output,report)
            print("Bank pressure source games",len(old),"of",len(jobs),flush=True)
    old.sort(key=lambda r:(r[0],r[2]))
    report["counterfactual_raw"]=old
    def label(branches):
        return np.mean([(w+.035*margin, .44*income, w,.030*near)
                        for w,margin,income,near,_ in branches],axis=0)
    group=[[],[]]
    for _,i,seat,strict,c in old:
        if c:group[i%4==0].append((c[3],label(c[5])-label(c[4]),.9 if strict else 1.,strict))
    n,m=map(len,group)
    result={};diag={}
    support=(4,2,1) if a.smoke else (55,18,8)
    if n>=support[0] and m>=support[1]:
        x,y,w,_=map(np.asarray,zip(*group[0]))
        hx,hy,hw,hs=map(np.asarray,zip(*group[1]))
        rms=np.maximum(.13,np.sqrt(np.average(x*x,axis=0,weights=w)))
        z=x/rms
        def target(ys,scale):return ys[:,0]+scale*ys[:,1]+ys[:,3]
        for name,(reg,scale) in HEADS.items():
            beta=np.linalg.solve(z.T@(z*w[:,None])+reg*w.sum()*np.eye(len(FEATURES)),
                 z.T@(w*target(y,scale)))/rms
            pred=hx@beta
            for floor in FLOORS:
                sel=pred>floor;count=int(sel.sum())
                out=np.average(hy[sel],axis=0,weights=hw[sel]) if count else np.zeros(4)
                akey=f"{name}:{floor}"
                eligible=(count>=support[2] and out[0]>.015 and out[1]>.045 and out[2]>=0)
                diag[akey]={"exposed":count,"terminal_utility_gain":float(out[0]),
                            "production_gain":float(out[1]),"win_gain":float(out[2]),
                            "strict_exposure":int(sum(hs[sel])),"eligible":bool(eligible),
                            "held_mixed_mse":float(np.average((pred-target(hy,scale))**2,weights=hw))}
                if eligible:result[akey]={"weights":[round(float(v),8) for v in beta],"floor":floor}
    report["fit_diagnostics"]={"source_games":len(old),"eligible_fit":n,"eligible_held":m,
                               "tapes_per_branch":2,"held_grouping":"board offset modulo four",
                               "arms":diag,"realized_by_split":realized(old),"support_floor":support,
                               "selected_metric":"held terminal utility plus 0.30*relative production"}
    save(a.output,report)
    print("Bank pressure fit",report["fit_diagnostics"],flush=True)
    return result,diag
