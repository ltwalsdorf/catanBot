"""Pair legal paid roads and measure their actual two-cycle outcomes."""
from copy import deepcopy
from diagnose_dice_variance import dice
from planning_road_completion import menu,FEATURES
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

HEADS={"construction":(.21,.38),"blend":(.16,.20),"terminal":(.22,.0)}
FLOORS=(.035,.065,.095)

def draw(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),
                   resource_observers=True)
    g=sim.game
    start=(12,21,30,39)[(i+focal)%4]
    for _ in range(20000):
        if g.winner is not None:return [seed,i,focal,strict,None]
        bot,v=sim.decision()
        lock=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==focal and v.turn>=start and a.kind=="road":
            choices=menu(bot,v,a,lock)
            if choices:
                # Three sampling strata broaden counterfactual support without
                # labeling anything using validation or future game state.
                mode=(i+2*focal)%3
                if mode==0:x=max(choices,key=lambda q:(q[1][6],q[1][0]))
                elif mode==1:x=max(choices,key=lambda q:(q[1][0],q[1][6]))
                else:x=choices[(seed+focal)%len(choices)]
                b,features,roots_a,roots_b=x
                turn=g.turn
                memo={}
                for t in sim.bots:
                    t=getattr(t,"bot",t)
                    model=getattr(t,"model",None)
                    if model is not None:memo[id(model)]=model
                tapes=[(seed*4+focal)^z^turn for z in (0xA36DB13,0x818EEC9)]
                start_points=g.score(focal,True)
                def branch(action,roots,tape):
                    future=deepcopy(sim,dict(memo));m=future.game
                    m.dice=dice(tape)
                    future.advance(action)
                    actual=[];near=None
                    for _ in range(20000):
                        if near is None and (m.turn>=turn+8 or m.winner is not None):
                            near=m.score(focal,True)-start_points
                        if m.winner is not None:
                            return [int(m.winner==focal),m.score(focal,True)-max(m.score(p,True)
                                for p in range(4) if p!=focal),near,actual]
                        k,w=future.decision();choice=k.choose(w)
                        if m.turn<turn+8 and w.seat==focal and choice.kind=="settlement":
                            z=choice.args[0];actual.append([z,m.turn-turn,int(z in roots)])
                        future.advance(choice)
                    raise RuntimeError("Unfinished road comparison")
                old=[branch(a,roots_a,d) for d in tapes];new=[branch(b,roots_b,d) for d in tapes]
                return [seed,i,focal,strict,[turn,a.args[0],b.args[0],features,roots_a,roots_b,old,new]]
        sim.advance(a)
    raise RuntimeError("Unfinished road source game")

def realized(rows):
    summary={}
    for name,held in (("fit",False),("held",True)):
        cases=[r[4] for r in rows if r[4] and (r[1]%4==0)==held]
        result={}
        for k,arm in ((6,"anchor"),(7,"alternative")):
            tapes=[t for c in cases for t in c[k]]
            result[arm]={"tapes":len(tapes),"wins":sum(x[0] for x in tapes),
                         "catchment_built":sum(any(s[2] for s in x[3]) for x in tapes),
                         "any_settlement":sum(bool(x[3]) for x in tapes)}
        summary[name]={"contexts":len(cases),**result}
    return summary

def fit(pool,a,report,calibration):
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)]
    old=report.get("counterfactual_raw",[])
    seen={(r[0],r[2]) for r in old}
    for j,r in enumerate(pool.map(draw,(t for t in jobs if (t[0],t[2]) not in seen),chunksize=2),1):
        old.append(r)
        if j%50==0:
            report["counterfactual_raw"]=old;save(a.output,report)
            print("road comparisons",len(old),"of",len(jobs),flush=True)
    old.sort(key=lambda r:(r[0],r[2]))
    report["counterfactual_raw"]=old
    def label(branches):
        return np.mean([(w+.03*margin, .72*any(own for _,_,own in a)+.20*bool(a)+.04*vp,w)
                        for w,margin,vp,a in branches],axis=0)
    group=[[],[]]
    for _,i,seat,strict,c in old:
        if not c:continue
        group[i%4==0].append((c[3],label(c[7])-label(c[6]),.85 if strict else 1.,strict))
    n,m=map(len,group)
    result={};diag={}
    if n>=(3 if a.smoke else 72) and m>=(2 if a.smoke else 24):
        x,y,w,_=map(np.asarray,zip(*group[0]))
        hx,hy,hw,hs=map(np.asarray,zip(*group[1]))
        rms=np.maximum(.13,np.sqrt(np.average(x*x,axis=0,weights=w)))
        z=x/rms
        for name,(reg,scale) in HEADS.items():
            beta=np.linalg.solve(z.T@(z*w[:,None])+reg*w.sum()*np.eye(len(FEATURES)),
                 z.T@(w*(y[:,0]+scale*y[:,1])))/rms
            pred=hx@beta
            for floor in FLOORS:
                sel=pred>floor;count=int(sel.sum())
                out=np.average(hy[sel],axis=0,weights=hw[sel]) if count else np.zeros(3)
                akey=f"{name}:{floor}"
                eligible=(count>=(1 if a.smoke else 10) and out[0]>.015 and out[1]>.025 and out[2]>=0)
                diag[akey]={"exposed":count,"terminal_utility_gain":float(out[0]),
                            "construction_gain":float(out[1]),"win_gain":float(out[2]),
                            "strict_exposure":int(sum(hs[sel])),"eligible":bool(eligible),
                            "held_mixed_mse":float(np.average((pred-hy[:,0]-scale*hy[:,1])**2,weights=hw))}
                if eligible:result[akey]={"weights":[round(float(v),8) for v in beta],"floor":floor}
    report["fit_diagnostics"]={"source_games":len(old),"eligible_fit":n,"eligible_held":m,
                               "tapes_per_branch":2,"held_grouping":"board offset modulo four",
                               "arms":diag,"realized_by_split":realized(old),"support_floor":[72,24,10],"selected_metric":"held terminal utility plus 0.25*construction"}
    save(a.output,report)
    print("Road completion fit",report["fit_diagnostics"],flush=True)
    return result,diag
