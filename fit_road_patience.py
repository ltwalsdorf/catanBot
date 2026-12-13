"""Frequency-matched waiting rules versus passive Ch120 scoring on fresh contexts."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from diagnose_dice_variance import dice
from planning_road_patience import context,simple,END
from planning_road_payback import menu as previous_menu
from planning_v2 import production
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

_PREVIOUS=None
def configure_reference(d):
    global _PREVIOUS
    _PREVIOUS=d["road_payback"]

def draw(job):
    seed,i,p,strict=job
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    start=(8,13,22,32,44,53)[(i+p)%6]
    for _ in range(15000):
        g=s.game
        if g.winner is not None or g.turn>120:return [seed,i,p,strict,None]
        b,v=s.decision()
        lock=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==p and v.turn>=start:
            x=context(b,v,a,lock)
            if x:
                memo={}
                for q in s.bots:
                    model=getattr(getattr(q,"bot",q),"model",None)
                    if model is not None:memo[id(model)]=model
                base=((seed*4+p)*256+v.turn)*16
                anchor=previous_menu(b,v,a,lock)
                options=[(sum(c*f for c,f in zip(_PREVIOUS["weights"],z)),move) for move,z in anchor]
                lead=max(options,key=lambda t:t[0],default=(0.,None))
                old_vote=lead[0]>_PREVIOUS["floor"] and lead[1]==END
                # The old head never runs in the continuation. Only its vote is
                # retained as a diagnostic on the unchanged champion observation.
                turn=g.turn;initial=g.score(p,True)
                def branch(move,k):
                    sim=deepcopy(s,dict(memo));m=sim.game
                    m.dice=dice(base+2*k);m.rng.seed(base+2*k+1)
                    sim.advance(move)
                    first=None
                    for _ in range(1800):
                        if m.winner is not None or m.turn>=turn+8:
                            home=m.score(p,True)-initial
                            rates=production(m.board,tuple(m.buildings),None)[p]
                            return [home,round(sum(rates),7),sum(m.players[p].cards),first,m.winner]
                        b,v=sim.decision();n=b.choose(v)
                        if m.actor==p and first is None and n.kind in ("city","settlement","road","buy"):
                            first=n.kind
                        sim.advance(n)
                    raise RuntimeError("Unfinished road patience continuation")
                old=[branch(a,k) for k in range(5)]
                new=[branch(END,k) for k in range(5)]
                return [seed,i,p,strict,[turn,a.args[0],[round(z,8) for z in x],bool(old_vote),old,new]]
        s.advance(a)
    raise RuntimeError("Unfinished road patience source")

def utility(a,b,p):
    wp=lambda w:1 if w==p else -.5 if w is not None else 0.
    return (b[0]-a[0]+.22*(b[1]-a[1])+.025*(min(8,b[2])-min(8,a[2]))+.60*(wp(b[4])-wp(a[4])),
            b[0]-a[0],float(b[3] in ("city","settlement"))-float(a[3] in ("city","settlement")))

def fit(pool,a,report,calibration):
    rows={(r[0],r[2]):r for r in report.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)
          if (s+i,p) not in rows]
    for j,r in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[r[0],r[2]]=r
        if j%80==0:
            report["labels_raw"]=[rows[k] for k in sorted(rows)];save(a.output,report)
            print("Road patience source games",len(rows),flush=True)
    report["labels_raw"]=[rows[k] for k in sorted(rows)]
    def samples(hold):
        ls=[]
        for seed,i,p,s,z in rows.values():
            if z is None or (i%4==0)!=hold:continue
            turn,edge,x,vote,old,new=z
            d=np.array([utility(q,r,p) for q,r in zip(old,new)])
            scorehash=int.from_bytes(sha256(f"{seed}:{p}:{turn}:{edge}".encode()).digest()[:8],"big")/2**64
            ls.append((x,vote,d[:2].mean(axis=0),d[2:].mean(axis=0),d.mean(axis=0),seed,s,scorehash))
        return ls
    fit,held=samples(False),samples(True)
    min_support=(8,4,2) if a.smoke else (200,64,12)
    report["fit_counts"]={"sources":len(rows),"train":len(fit),"held":len(held),"tapes":5,
        "held_boards":len({x[5] for x in held}),"old_yes_train":sum(x[1] for x in fit),"old_yes_held":sum(x[1] for x in held)}
    if len(fit)<min_support[0] or len(held)<min_support[1]:
        save(a.output,report)
        return {},{}
    T, TV, *tail = (np.asarray(z) for z in zip(*fit))
    H, HV, U1, U2, U, boards, strict, hh = (np.asarray(z) for z in zip(*held))
    rate=float(np.mean(TV))
    def summary(mask):
        n=int(mask.sum())
        vals=U[mask].mean(axis=0) if n else np.zeros(3)
        parts=[float(x[mask,0].mean()) if n else 0. for x in (U1,U2)]
        ss=U[mask & strict,0]
        return {"count":n,"boards":len(set(boards[mask])),"gain":float(vals[0]),"own_vp":float(vals[1]),
               "point_build_first":float(vals[2]),"split":parts,
               "strict_n":len(ss),"strict_gain":float(ss.mean()) if len(ss) else None}
    control=summary(hh<rate)
    prior=summary(HV)
    report["diagnostics"]={"fit_matched_rate":rate,"hash_baseline":control,"historical_head_votes_only":prior,"profiles":{}}
    rank=report["diagnostics"]["profiles"];out={}
    for kind in ("reserve","city","route"):
        vals=np.array([simple(x,kind) for x in T])
        pred=np.array([simple(x,kind) for x in H])
        for exposure in (.72,1.,1.28):
            target=round(len(T)*rate*exposure)
            q=float(np.quantile(vals,1-max(1,min(len(T)-1,target))/len(T)))
            s=summary(pred>q)
            ok=(s["count"]>=min_support[2] and s["boards"]>=min_support[2]*.62 and
                s["gain"]>=.062 and s["gain"]>=control["gain"]+.025 and min(s["split"])>.012 and
                s["own_vp"]>=.015 and (s["strict_n"]<7 or s["strict_gain"]>=-.035))
            key=f"{kind}:{exposure}"
            rank[key]={**s,"floor":q,"eligible":bool(ok)}
            if ok:out[key]={"kind":kind,"floor":round(q,8)}
    save(a.output,report);print(report["fit_counts"],report["diagnostics"],flush=True)
    return out,rank
