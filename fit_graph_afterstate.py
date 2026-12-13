"""Learn a nonlinear afterstate difference with a no-topology ablation."""
from collections import Counter
from copy import deepcopy
from random import Random
from diagnose_dice_variance import dice
from planning_graph_afterstate import FEATURES,DIM,GRAPH,WIDTH,menu,configure
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
import numpy as np

def draw(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),
                   resource_observers=True)
    rng=Random(seed*4+focal)
    start=(18,24,33,43,49,58)[(i+focal)%6]
    for _ in range(20000):
        g=sim.game
        if g.winner is not None:return [seed,i,focal,strict,None]
        bot,v=sim.decision();lock=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if (v.seat==focal and v.turn>=start and
            (i%5!=0 or a.kind in ("confirm","cancel") or v.turn>=70)):
            x,options=menu(bot,v,a,lock)
            if options:
                mode=(i+2*focal)%4
                if mode==0:b,y,gap=max(options,key=lambda row:row[2])
                elif mode==1:b,y,gap=rng.choice([o for o in options if o[0].kind!=a.kind] or options)
                elif mode==2:b,y,gap=rng.choice([o for o in options if o[0].kind==a.kind] or options)
                else:b,y,gap=rng.choice(options)
                turn=g.turn
                memo={}
                for t in sim.bots:
                    t=getattr(t,"bot",t)
                    model=getattr(t,"model",None)
                    if model is not None:memo[id(model)]=model
                tapes=[(seed*4+focal)^z^turn for z in (0x63A72AC,0xC5317F5)]
                start_points=g.score(focal,True)
                def branch(action,tape):
                    future=deepcopy(sim,dict(memo));m=future.game
                    m.dice=dice(tape)
                    future.advance(action);near=None
                    for _ in range(20000):
                        if near is None and (m.turn>=turn+8 or m.winner is not None):
                            near=m.score(focal,True)-start_points
                        if m.winner is not None:
                            return [int(m.winner==focal),m.score(focal,True)-max(m.score(p,True)
                                for p in range(4) if p!=focal),near]
                        k,w=future.decision();future.advance(k.choose(w))
                    raise RuntimeError("Unfinished graph-afterstate branch")
                old=[branch(a,t) for t in tapes];new=[branch(b,t) for t in tapes]
                return [seed,i,focal,strict,[turn,[a.kind,a.args],[b.kind,b.args],gap,
                       [round(t,7) for t in x],[round(t,7) for t in y],old,new,tapes]]
        sim.advance(a)
    raise RuntimeError("Unfinished graph-afterstate source")

def fit(pool,a,report,calibration):
    jobs=[(s+i,i,p,strict) for s,n,strict in calibration.values() for i in range(n) for p in range(4)]
    raw={(r[0],r[2]):r for r in report.get("counterfactual_raw",[])}
    for j,r in enumerate(pool.map(draw,(t for t in jobs if (t[0],t[2]) not in raw),chunksize=2),1):
        raw[r[0],r[2]]=r
        if j%64==0:
            report["counterfactual_raw"]=[raw[k] for k in sorted(raw)]
            save(a.output,report)
            print("Graph afterstate sources",len(raw),"of",len(jobs),flush=True)
    report["counterfactual_raw"]=[raw[k] for k in sorted(raw)]
    def atoms(rows):
        ans=[]
        family=Counter((r[4][1][0],r[4][2][0]) for r in rows)
        for r in rows:
            turn,a,b,gap,x,y,old,new,_=r[4]
            diff=np.mean([(v[0]-u[0]+.032*(v[1]-u[1]),np.clip((v[2]-u[2])/3,-1.,1.),v[0]-u[0])
                           for u,v in zip(old,new)],axis=0)
            weight=(.85 if r[3] else 1.)/max(1.,family[a[0],b[0]]/45)**.26
            ans.append((x,y,diff,weight,gap,int(a[0] in ("confirm","cancel"))))
        return tuple(map(np.asarray,zip(*ans)))
    rows=[r for r in raw.values() if r[4]]
    main=[r for r in rows if r[1]%5];hold=[r for r in rows if not r[1]%5]
    report["fit_counts"]={"fit":len(main),"board_held":len(hold),"source_games":len(raw),
          "pair_families":{"->".join(k):v for k,v in Counter((r[4][1][0],r[4][2][0]) for r in rows).items()},
          "paired_tapes":2,"held_boards":"offset modulo five"}
    support=(6,3,2) if a.smoke else (180,48,22)
    if len(main)<support[0] or len(hold)<support[1]:
        save(a.output,report)
        return {},{}
    x,y,t,w,_,_=atoms(main);hx,hy,ht,hw,hg,htrade=atoms(hold)
    center=np.mean(np.concatenate((x,y)),axis=0)
    scale=1/np.maximum(.14,np.std(np.concatenate((x,y)),axis=0))
    x,y,hx,hy=[(z-center)*scale for z in (x,y,hx,hy)]
    wt=w/w.sum()
    def arr(z):return np.round(z,6).tolist()
    def err(z):return float(np.average((z-ht[:,0])**2,weights=hw))
    diagnostics={"neutral_mse":err(np.zeros(len(hx))),"arms":{},"holds":{}}
    result={}
    preds={}
    for variant in ("flat","graph"):
        mask=np.ones(DIM)
        if variant=="flat":mask[-len(GRAPH):]=0
        A,Z,C,D=(arr_*mask for arr_ in (x,y,hx,hy))
        for aux in (0.,.38):
            for regularization in (.032,.09):
                rng=np.random.default_rng(371619)
                W=rng.normal(0,.14,size=(DIM,WIDTH));B=np.zeros(WIDTH)
                V=rng.normal(0,.12,size=(WIDTH,2))
                ws=np.array([1.,aux])
                for epoch in range(245):
                    S=np.tanh(A@W+B);T=np.tanh(Z@W+B)
                    gap=T-S
                    E=2*((gap@V)-t[:,:2])*ws*wt[:,None]
                    gx=-(E@V.T)*(1-S*S);gy=(E@V.T)*(1-T*T)
                    rate=.18 if epoch<145 else .075
                    W-=rate*(A.T@gx+Z.T@gy+regularization*W)
                    B-=rate*((gx+gy).sum(axis=0)+.014*B)
                    V-=rate*(gap.T@E+regularization*V)
                pred=(np.tanh(D@W+B)-np.tanh(C@W+B))@V[:,0]
                name=f"{variant}:{aux}:{regularization}"
                preds[name]=(pred,W*mask[:,None],B,V[:,0])
                diagnostics["holds"][name]={"mse":err(pred),"mean_abs_gap":float(np.mean(abs(pred)))}
    ref=min((x for x in preds if x.startswith("flat:")),key=lambda x:diagnostics["holds"][x]["mse"])
    ref_error=diagnostics["holds"][ref]["mse"]
    diagnostics["flat_reference"]=ref
    ranking={}
    for name,(pred,W,B,V) in preds.items():
        if not name.startswith("graph:"):continue
        for floor in (.035,.060,.095):
            exposed=(pred+.011*np.minimum(0.,hg))>floor
            n=int(exposed.sum())
            out=np.average(ht[exposed],axis=0,weights=hw[exposed]) if n else np.zeros(3)
            key=f"{name}:{floor}"
            mse=diagnostics["holds"][name]["mse"]
            approved=(n>=support[2] and out[0]>.026 and out[2]>=.012 and out[1]>=-.045 and
                      mse<diagnostics["neutral_mse"]-.001 and mse<=ref_error+.0015)
            ranking[key]={"exposed":n,"terminal_utility_gain":float(out[0]),
                         "win_gain":float(out[2]),"short_vp_gain":float(out[1]),
                         "trade_choices":int(sum(htrade[exposed])),"mse":mse,"eligible":bool(approved)}
            if approved:
                pack=dict(center=arr(center),scale=arr(scale),hidden=arr(W.T),bias=arr(B),terminal=arr(V),floor=floor)
                configure(pack);result[key]=pack
    diagnostics["arms"]=ranking
    report["fit_diagnostics"]=diagnostics
    save(a.output,report)
    print("Graph afterstate fit",report["fit_counts"],diagnostics,flush=True)
    return result,ranking
