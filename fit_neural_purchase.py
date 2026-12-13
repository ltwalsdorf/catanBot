"""Matched terminal outcomes plus early VP as an auxiliary representation target."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from random import Random
from collections import Counter
from diagnose_dice_variance import dice
from planning_neural_purchase import policy,candidates,allowed,ARCH,WIDTH,read_net
import train_discard_horizon as core
from run import Simulation
from train_planning_v2 import save
import validate_strong as standard

core.policy=policy

def item(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    rng=Random(seed*4+focal)
    not_before=(i%6)*8+8
    for _ in range(16000):
        if sim.game.winner is not None:return [seed,i,focal,strict,None]
        bot,v=sim.decision()
        queued=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==focal and v.turn>=not_before and allowed(bot,v,a,queued):
            x,options=candidates(bot,v,a)
            if options:
                # Mix the closest heuristic alternative with coverage across action families.
                alt,y,score=(options[0] if len(options)==1 else
                             max(options,key=lambda row:row[2]) if i%3==0 else rng.choice(options))
                memo={}
                for entry in sim.bots:
                    t=getattr(entry,"bot",entry)
                    if hasattr(t,"model"):memo[id(t.model)]=t.model
                own_start=sim.game.score(focal,True)
                cutoff=v.turn+8
                def resolve(act,tape):
                    branch=deepcopy(sim,dict(memo))
                    branch.game.dice=dice(tape)
                    g=branch.game
                    branch.advance(act)
                    quick=None
                    for _ in range(16000):
                        if quick is None and g.turn>cutoff:quick=g.score(focal,True)-own_start
                        if g.winner is not None:
                            return [int(g.winner==focal),
                                g.score(focal,True)-max(g.score(p,True) for p in range(4) if p!=focal),
                                quick if quick is not None else g.score(focal,True)-own_start]
                        q,w=branch.decision()
                        branch.advance(q.choose(w))
                    raise ValueError("Unfinished fitted branch")
                tapes=[(seed*4+focal)^salt^v.turn for salt in (0x1e56a752,0x32cc8181)]
                return [seed,i,focal,strict,[a.kind,alt.kind,v.turn,
                           [round(z,7) for z in x],[round(z,7) for z in y],
                           [[resolve(a,t),resolve(alt,t)] for t in tapes]]]
        sim.advance(a)
    raise ValueError("Unfinished source game")

def fit(pool,a,report):
    import numpy as np
    raw={(r[0],r[2]):r for r in report.get("rollout_samples",[])}
    jobs=((s+i,i,f,strict) for s,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.rollout_boards) for f in range(4) if (s+i,f) not in raw)
    for n,r in enumerate(pool.map(item,jobs,chunksize=2),1):
        raw[r[0],r[2]]=r
        if n%48==0:
            report["rollout_samples"]=list(raw.values());save(a.output,report)
            print("matched rollout games",len(raw),"/",a.rollout_boards*8,flush=True)
    rows=[raw[k] for k in sorted(raw)]
    report["rollout_samples"]=rows
    by_pair=Counter((r[4][0],r[4][1]) for r in rows if r[4])
    def unpack(val):
        xx,yy,labels,weights=[],[],[],[]
        for _,i,_,strict,e in rows:
            if not e or (i%5==0)!=val:continue
            a,b,_,x,y,tapes=e
            xx.append(x); yy.append(y)
            labels.append([(sum((v[0]-u[0])+.025*(v[1]-u[1]) for u,v in tapes)/len(tapes)),
                           sum(max(-3,min(3,v[2]-u[2]))/3 for u,v in tapes)/len(tapes)])
            weights.append((.76 if strict else 1.)/max(1.,by_pair[a,b]/30)**.30)
        return map(np.asarray,(xx,yy,labels,weights))
    x,y,t,w=unpack(False);hx,hy,ht,hw=unpack(True)
    if len(x)<(8 if a.smoke else 160) or len(hx)<(3 if a.smoke else 35):
        raise ValueError("Too few matched rollout pairs")
    center=np.mean(np.concatenate((x,y)),axis=0)
    scale=1/np.maximum(.18,np.std(np.concatenate((x,y)),axis=0))
    x,y,hx,hy=[(z-center)*scale for z in (x,y,hx,hy)]
    wt=w/w.sum()
    def error(p):return float(np.average((p-ht[:,0])**2,weights=hw))
    def arr(z):return np.round(z,5).tolist()
    df=y-x
    reg=.17
    v=np.linalg.solve(df.T@(df*wt[:,None])+reg*np.eye(x.shape[1]),df.T@(t[:,0]*wt))
    pack={"center":arr(center),"scale":arr(scale),"floor":.02}
    nets={"linear":{**pack,"family":"linear","hidden":[],"bias":[],"terminal":arr(v)}}
    diagnostics={"linear":error((hy-hx)@v),"zero":error(np.zeros(len(hx)))}
    for family,aux in (("terminal",0.),("multitask",.44)):
        rng=np.random.default_rng(831740)
        W=rng.normal(0,.15,size=(x.shape[1],WIDTH))
        B=np.zeros(WIDTH)
        V=rng.normal(0,.14,size=(WIDTH,2))
        # Fit the score difference, not an absolute estimate of the hidden position.
        ws=np.array([1.,aux])
        for epoch in range(260):
            X=np.tanh(x@W+B);Y=np.tanh(y@W+B)
            gap=Y-X
            E=2*((gap@V)-t)*ws*wt[:,None]
            gx=-(E@V.T)*(1-X*X);gy=(E@V.T)*(1-Y*Y)
            dV=gap.T@E+.07*V
            dW=x.T@gx+y.T@gy+.036*W
            dB=(gx+gy).sum(axis=0)+.014*B
            rate=.17 if epoch<160 else .08
            W-=rate*dW;B-=rate*dB;V-=rate*dV
        delta=np.tanh(hy@W+B)-np.tanh(hx@W+B)
        diagnostics[family]=error(delta@V[:,0])
        nets[family]={**pack,"family":family,"hidden":arr(W.T),"bias":arr(B),"terminal":arr(V[:,0])}
    for c in nets.values():read_net(c)
    report.update(learned_weights=nets,fit_diagnostics={"rows":len(rows),"train":len(x),"board_held":len(hx),
                  "counts":{"->".join(k):v for k,v in by_pair.items()},"held_terminal_mse":diagnostics})
    print("Neural fitting pairs",len(x),len(hx),diagnostics,flush=True)
    save(a.output,report)
    return nets
