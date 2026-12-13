"""Learn a bank/build trade veto using short real-game forced-line continuations."""
from copy import deepcopy
from collections import Counter
from diagnose_dice_variance import dice
from planning_trade_substitute import menu,CONF,CANCEL,FEATURES
from planning_v2 import production
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

def draw(job):
    seed,i,p,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    start=(3,10,16,22,28,34)[(i+p)%6]
    for _ in range(15000):
        g=sim.game
        if g.winner is not None or g.turn>124:return [seed,i,p,strict,None]
        b,v=sim.decision()
        locked=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==p and v.turn>=start:
            cand=menu(b,v,a,locked)
            if cand:
                x,cancel,confirm=cand
                memo={}
                for ai in sim.bots:
                    model=getattr(getattr(ai,"bot",ai),"model",None)
                    if model is not None:memo[id(model)]=model
                turn=g.turn;o=v.offer
                rival=o.target if p==o.maker else o.maker
                tape=((seed*4+p)*256+turn)*16
                def branch(path,k):
                    s=deepcopy(sim,dict(memo));m=s.game
                    m.dice=dice(tape+2*k);m.rng.seed(tape+2*k+1)
                    ref=[m.score(j,True) for j in range(4)]
                    for move in path:
                        if m.winner is not None:break
                        m.validate(move);s.advance(move)
                    for _ in range(2200):
                        if m.winner is not None or m.turn>=turn+8:
                            f=m.score(p,True)-ref[p]
                            t=m.score(rival,True)-ref[rival]
                            ps=production(m.board,tuple(m.buildings),None)
                            own=sum(ps[p]);opp=sum(ps[rival])
                            return [f,t,round(own,7),round(opp,7),sum(m.players[p].cards),
                                    sum(m.players[rival].cards),m.winner]
                        b,v=s.decision();s.advance(b.choose(v))
                    raise RuntimeError("Unfinished trade-substitute case")
                old=[branch((CONF,),k) for k in range(5)]
                new=[branch((CANCEL,*cancel),k) for k in range(5)]
                return [seed,i,p,strict,[turn,[o.maker,o.target,o.give,o.take],
                    [[a.kind,a.args] for a in cancel],[[a.kind,a.args] for a in confirm],
                    [round(t,8) for t in x],old,new]]
        sim.advance(a)
    raise RuntimeError("Unfinished trade-substitute source")

def target(old,new,p):
    a,b,c,d,e,f,w=old
    A,B,C,D,E,F,W=new
    outcome=lambda t:1 if t==p else -.5 if t is not None else 0.
    mine=A-a+.12*(C-c)+.030*(min(E,8)-min(e,8))
    theirs=B-b+.12*(D-d)+.025*(min(F,8)-min(f,8))
    return (mine-.48*theirs+.65*(outcome(W)-outcome(w)),mine,theirs,A-a)

def fit(pool,a,report,calibration):
    rows={(r[0],r[2]):r for r in report.get("labels_raw",[])}
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)
          if (s+i,p) not in rows]
    for j,r in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[r[0],r[2]]=r
        if j%80==0:
            report["labels_raw"]=[rows[k] for k in sorted(rows)]
            save(a.output,report)
            print("Trade substitute source games",len(rows),flush=True)
    report["labels_raw"]=[rows[k] for k in sorted(rows)]
    def atoms(hold):
        ls=[]
        for seed,i,p,strict,z in rows.values():
            if z is None or (i%4==0)!=hold:continue
            _,_,_,_,x,old,new=z
            d=np.array([target(r,s,p) for r,s in zip(old,new)])
            ls.append((x,d.mean(axis=0),d[:2].mean(axis=0),d[2:].mean(axis=0),seed,strict))
        return ls
    tr,ho=atoms(False),atoms(True)
    support=(6,3,2) if a.smoke else (100,40,16)
    data=[r[4] for r in rows.values() if r[4]]
    report["fit_counts"]={"sources":len(rows),"train":len(tr),"held":len(ho),"tapes":5,
           "held_boards":len({x[4] for x in ho}),"actions":dict(Counter(z[2][0][0] for z in data))}
    if len(tr)<support[0] or len(ho)<support[1]:
        save(a.output,report)
        print("Below fit support",report["fit_counts"],flush=True)
        return {},{}
    x,y,*_=(np.asarray(t) for t in zip(*tr))
    h,g,g1,g2,boards,strict=(np.asarray(q) for q in zip(*ho))
    scale=np.maximum(.13,np.sqrt(np.mean(x*x,axis=0)))
    M=x/scale; null=float(np.mean(g[:,0]**2))
    rank={};out={}
    for name,wanted in (("relative",y[:,0]),("avoid-helping",y[:,0]-.15*y[:,2])):
        for reg in (.14,.34):
            w=np.linalg.solve(M.T@M+reg*len(M)*np.eye(len(FEATURES)),M.T@wanted)/scale
            pred=h@w
            mse=float(np.mean((pred-g[:,0])**2))
            for floor in (.023,.055,.095):
                take=pred>floor
                n=int(sum(take)); b=len(set(boards[take]))
                stats=g[take].mean(axis=0) if n else np.zeros(4)
                halves=[float(a[take,0].mean()) if n else 0. for a in (g1,g2)]
                ss=g[take & strict,0]
                ok=(n>=support[2] and b>=support[2]*.68 and min(halves)>.012 and stats[0]>.055
                    and stats[1]>=-.02 and stats[3]>=-.025 and mse<null-.001 and
                    (len(ss)<9 or ss.mean()>=-.065))
                key=f"{name}:{reg}:{floor}"
                rank[key]={"exposed":n,"exposed_boards":b,"utility_gain":float(stats[0]),
                           "own_gain":float(stats[1]),"rival_gain":float(stats[2]),
                           "own_vp_gain":float(stats[3]),"split":halves,"mse":mse,
                           "strict_exposed":len(ss),"strict_gain":float(ss.mean()) if len(ss) else None,"eligible":bool(ok)}
                if ok:out[key]={"weights":np.round(w,8).tolist(),"floor":floor}
    report["diagnostics"]={"null_mse":null,"profiles":rank}
    save(a.output,report);print(report["fit_counts"],report["diagnostics"],flush=True)
    return out,rank
