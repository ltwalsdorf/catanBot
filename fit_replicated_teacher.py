"""Distill a legal afterstate residual from six paired games per action."""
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

TAPES=tuple(range(6))

def tape_seeds(seed, focal, turn):
    """Injective across boards, focal seats, menu turns and tape indices."""
    base=((seed*4+focal)*256+turn)*8
    return [base+q for q in TAPES]

def draw(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),
                   resource_observers=True)
    rng=Random(seed*4+focal)
    start=(19,26,35,45,61,77)[(i+focal)%6]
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
                if mode in (0,1):b,y,gap=max(options,key=lambda row:row[2])
                elif mode==2:b,y,gap=rng.choice([o for o in options if o[0].kind==a.kind] or options)
                else:b,y,gap=rng.choice(options)
                turn=g.turn
                memo={}
                for t in sim.bots:
                    t=getattr(t,"bot",t)
                    model=getattr(t,"model",None)
                    if model is not None:memo[id(model)]=model
                tapes=tape_seeds(seed,focal,turn)
                start_points=g.score(focal,True)-sum(g.score(q,True) for q in range(4) if q!=focal)/3
                def branch(action,tape):
                    future=deepcopy(sim,dict(memo));m=future.game
                    m.dice=dice(tape)
                    future.advance(action);near=None
                    for _ in range(20000):
                        if near is None and (m.turn>=turn+8 or m.winner is not None):
                            near=m.score(focal,True)-sum(m.score(q,True) for q in range(4) if q!=focal)/3-start_points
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
    rows=[r for r in raw.values() if r[4]]
    train=[r for r in rows if r[1]%4]
    hold=[r for r in rows if not r[1]%4]
    support=(12,4,3) if a.smoke else (235,120,25)
    report["fit_counts"]={"fit":len(train),"board_held":len(hold),"source_games":len(raw),
          "pair_families":{"->".join(k):v for k,v in Counter((r[4][1][0],r[4][2][0]) for r in rows).items()},
          "paired_tapes":len(TAPES),"held_boards":"every fourth board; all focal seats on same side"}
    save(a.output,report)
    if len(train)<support[0] or len(hold)<support[1]:
        return {},{}

    def atoms(rows):
        ans=[]
        family=Counter((r[4][1][0],r[4][2][0]) for r in rows)
        for r in rows:
            turn,a,b,gap,x,y,old,new,_=r[4]
            tapes=np.asarray([(v[0]-u[0]+.045*(v[1]-u[1]),np.clip((v[2]-u[2])/3,-1.,1.),v[0]-u[0])
                           for u,v in zip(old,new)])
            weight=(.90 if r[3] else 1.)/max(1.,family[a[0],b[0]]/45)**.22
            ans.append((x,y,tapes.mean(axis=0),tapes[:3].mean(axis=0),tapes[3:].mean(axis=0),weight,gap,
                        int(a[0] in ("confirm","cancel")),r[0]))
        return tuple(map(np.asarray,zip(*ans)))

    x,y,t,t1,t2,w,_,_,_=atoms(train)
    hx,hy,ht,ht1,ht2,hw,hg,htrade,board=atoms(hold)
    center=np.mean(np.concatenate((x,y)),axis=0)
    scale=1/np.maximum(.14,np.std(np.concatenate((x,y)),axis=0))
    x,y,hx,hy=[(z-center)*scale for z in (x,y,hx,hy)]
    # Disagreement on fit boards only; small leverage cap so high-variance
    # decisions still contribute. Holdout scores are not precision-reweighted.
    uncertainty=np.abs(t1[:,0]-t2[:,0])
    wt=w/(.32+np.minimum(.80,uncertainty))
    wt/=wt.sum()
    def arr(z):return np.round(z,6).tolist()
    def err(z):return float(np.average((z-ht[:,0])**2,weights=hw))
    baseline=err(np.zeros(len(hx)))
    diagnostics={"neutral_mse":baseline,"arms":{},"holds":{},"fit_weights":"bounded split-tape disagreement"}
    result={}
    preds={}
    for variant in ("flat","graph"):
        mask=np.ones(DIM)
        if variant=="flat":mask[-len(GRAPH):]=0
        A,Z,C,D=(arr_*mask for arr_ in (x,y,hx,hy))
        for aux in (.20,.60):
            for regularization in (.018,.045):
                rng=np.random.default_rng(13911018)
                W=rng.normal(0,.13,size=(DIM,WIDTH));B=np.zeros(WIDTH)
                V=rng.normal(0,.10,size=(WIDTH,2))
                ws=np.array([1.,aux])
                for epoch in range(300):
                    S=np.tanh(A@W+B);T=np.tanh(Z@W+B)
                    gap=T-S
                    E=2*((gap@V)-t[:,:2])*ws*wt[:,None]
                    gx=-(E@V.T)*(1-S*S);gy=(E@V.T)*(1-T*T)
                    rate=.16 if epoch<195 else .066
                    W-=rate*(A.T@gx+Z.T@gy+regularization*W)
                    B-=rate*((gx+gy).sum(axis=0)+.012*B)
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
        for floor in (.020,.045,.075):
            exposed=(pred+.011*np.minimum(0.,hg))>floor
            n=int(exposed.sum())
            out=np.average(ht[exposed],axis=0,weights=hw[exposed]) if n else np.zeros(3)
            halves=[float(np.average(h[exposed,0],weights=hw[exposed])) if n else 0. for h in (ht1,ht2)]
            bcount=len(set(board[exposed]))
            key=f"{name}:{floor}"
            mse=diagnostics["holds"][name]["mse"]
            approved=(n>=support[2] and bcount>=support[2]*.64 and min(halves)>.009 and
                      out[0]>.035 and out[2]>=.02 and out[1]>=-.025 and mse<baseline-.001 and
                      mse<=ref_error+.0007)
            ranking[key]={"exposed":n,"exposed_boards":bcount,"terminal_utility_gain":float(out[0]),
                         "split_terminal_gains":halves,"win_gain":float(out[2]),"short_vp_gain":float(out[1]),
                         "trade_choices":int(sum(htrade[exposed])),"mse":mse,"eligible":bool(approved)}
            if approved:
                pack=dict(center=arr(center),scale=arr(scale),hidden=arr(W.T),bias=arr(B),terminal=arr(V),floor=floor)
                configure(pack);result[key]=pack
    diagnostics["arms"]=ranking
    report["fit_diagnostics"]=diagnostics
    save(a.output,report)
    print("Replicated teacher",report["fit_counts"],diagnostics,flush=True)
    return result,ranking
