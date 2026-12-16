"""Train a shared antisymmetric action network using paired outcomes."""
from copy import deepcopy
from collections import Counter
from random import Random
import numpy as np
from diagnose_dice_variance import dice
from planning_neural_duel import allowed,feature_menu,permitted,FEATURES,WIDTH
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

FLOORS=(.075,.13,.21)
MODES=("all","safe","same")

def draw(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),
                   resource_observers=True)
    game=sim.game
    rng=Random(seed*4+focal)
    lower=(12,23,34,45)[(i+focal)%4]
    off=(seed+focal)%3
    for _ in range(20000):
        if game.winner is not None:return [seed,i,focal,strict,None]
        bot,v=sim.decision();q=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==focal and v.turn>=lower and allowed(bot,v,a,q):
            rows=feature_menu(bot,v,a)
            if rows and off==0:
                x,options=rows
                top=max(options,key=lambda z:z[2])
                candidates=[top]
                diff=[p for p in options if p[0]!=top[0] and (p[0].kind!=top[0].kind)]
                available=diff or [p for p in options if p[0]!=top[0]]
                if available:candidates.append(rng.choice(available))
                memo={}
                for m in sim.bots:
                    m=getattr(m,"bot",m)
                    model=getattr(m,"model",None)
                    if model is not None:memo[id(model)]=model
                start=game.turn
                points=game.score(focal,True)
                tapes=tuple((seed*4+focal)^z^start for z in (0xA30182B,0x190DA37,0x76810D9))
                def branch(move,tape):
                    f=deepcopy(sim,dict(memo));g=f.game
                    g.dice=dice(tape);f.advance(move);soon=None
                    for _ in range(20000):
                        if soon is None and (g.turn>=start+8 or g.winner is not None):
                            soon=g.score(focal,True)-points
                        if g.winner is not None:
                            return [int(g.winner==focal),g.score(focal,True)-max(
                                g.score(k,True) for k in range(4) if k!=focal),soon]
                        t,w=f.decision()
                        f.advance(t.choose(w))
                    raise ValueError("Unfinished paired continuation")
                anchor=[branch(a,d) for d in tapes]
                alts=[[b.kind,b.args,z,g,[branch(b,d) for d in tapes]] for b,z,g in candidates]
                return [seed,i,focal,strict,[start,v.scores[focal],a.kind,a.args,x,anchor,alts]]
            if rows:off-=1
        sim.advance(a)
    raise ValueError("Unfinished source game")

def unpack(rows,held):
    vectors=[];meta=[]
    for seed,i,focal,strict,c in rows:
        if not c or (i%5==0)!=held:continue
        _,_,a,_,x,old,alts=c
        for b,_,z,g,new in alts:
            win=sum(n[0]-o[0] for o,n in zip(old,new))/len(old)
            margin=sum(n[1]-o[1] for o,n in zip(old,new))/len(old)
            tempo=sum(n[2]-o[2] for o,n in zip(old,new))/len(old)
            vectors.append((x,z,win,margin,tempo,(.85 if strict else 1.)/len(alts)))
            meta.append((seed,focal,a,b,g,strict))
    return list(map(np.asarray,zip(*vectors))),meta

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-25,25)))

def train(x,z,y,obs,seed,penalty):
    rng=np.random.default_rng(seed)
    all_x=np.concatenate((x,z))
    mu=all_x.mean(axis=0)
    sigma=np.maximum(.18,all_x.std(axis=0))
    x=(x-mu)/sigma;z=(z-mu)/sigma
    w=rng.normal(0,.115,(len(FEATURES),WIDTH));b=np.zeros(WIDTH);u=rng.normal(0,.10,WIDTH)
    weight=(obs/obs.sum())[:,None]
    # Batch descent is deterministic; finite differences are unnecessary.
    for i in range(440):
        p=np.tanh(x@w+b);q=np.tanh(z@w+b)
        dy=(sigmoid((q-p)@u)-y)[:,None]*weight
        d0=dy*(-u)*(1-p*p);d1=dy*u*(1-q*q)
        eta=.16/(1+.004*i)
        gu=(dy*(q-p)).sum(axis=0)+penalty*u
        gw=x.T@d0+z.T@d1+penalty*w
        gb=(d0+d1).sum(axis=0)+penalty*b
        w-=eta*gw;b-=eta*gb;u-=eta*gu
    beta=w/sigma[:,None];bias=b-mu@beta
    return {"w":np.round(beta.T,6).tolist(),"b":np.round(bias,6).tolist(),"u":np.round(u,6).tolist()}

def assess(raw,held,meta,scope,floor):
    x,z,win,margin,tempo,w=held
    mat=np.asarray(raw["w"]).T;b=np.asarray(raw["b"]);u=np.asarray(raw["u"])
    pred=(np.tanh(z@mat+b)-np.tanh(x@mat+b))@u
    # Pick at most one alternative actually labeled per source root, like Play.
    winners={}
    for j,(s,p,a,k,g,strict) in enumerate(meta):
        if pred[j]<=floor or not permitted(scope,a,k):continue
        key=(s,p)
        if key not in winners or (pred[j],g)>(pred[winners[key]],meta[winners[key]][4]):
            winners[key]=j
    ids=list(winners.values())
    gain=float(np.average(win[ids],weights=w[ids])) if ids else 0.
    pos=float(np.average((win+.028*margin)[ids],weights=w[ids])) if ids else 0.
    target=np.clip(.5+.5*win,0,1)
    r=np.clip(sigmoid(pred),.0001,.9999)
    loss=float(np.average(-(target*np.log(r)+(1-target)*np.log(1-r)),weights=w))
    strong=sum(meta[j][5] for j in ids)
    return {"exposed":len(ids),"strict_exposure":strong,"terminal_win_gain":gain,
            "terminal_utility_gain":pos,"logloss":loss,"null_logloss":float(np.log(2)),
            "anchor_kinds":dict(Counter(meta[j][2] for j in ids)),
            "prediction_abs_p95":float(np.percentile(abs(pred),95)),
            "max_positive_prediction":float(max(pred))}

def fit(pool,a,report,calibration):
    jobs=[(seed+i,i,p,strict) for seed,n,strict in calibration.values() for i in range(n) for p in range(4)]
    raw=report.get("duel_samples",[]);have={(q[0],q[2]) for q in raw}
    for j,r in enumerate(pool.map(draw,(t for t in jobs if (t[0],t[2]) not in have),chunksize=2),1):
        raw.append(r)
        if j%72==0:
            report["duel_samples"]=raw;save(a.output,report)
            print("paired neural sources",len(raw),"of",len(jobs),flush=True)
    raw.sort(key=lambda q:(q[0],q[2]))
    report["duel_samples"]=raw
    models={};diag={};nets={}
    fitset,tr=unpack(raw,False)
    held,te=unpack(raw,True)
    x,z,win,margin,tempo,w=fitset
    n,m=len(tr),len(te)
    if n>=(3 if a.smoke else 130) and m>=(2 if a.smoke else 50):
        for name,extra,penalty,seed in (("terminal",0.,.024,31),("balanced",.10,.036,32),("regular",.035,.060,33)):
            y=np.clip(.5+.5*win+.016*margin+extra*tempo,.015,.985)
            net=train(x,z,y,w,seed,penalty)
            nets[name]=net
            for scope in MODES:
                for floor in FLOORS:
                    d=assess(net,held,te,scope,floor)
                    key=f"{name}:{scope}:{floor}"
                    d["eligible"]=(d["exposed"]>=(1 if a.smoke else 14) and
                        d["strict_exposure"]>=(0 if a.smoke else 3) and d["terminal_utility_gain"]>.02
                        and d["terminal_win_gain"]>.015 and d["logloss"]<=d["null_logloss"]+.001)
                    diag[key]=d
                    if d["eligible"]:models[key]={**net,"floor":floor,"scope":scope}
    report["fit_diagnostics"]={"source_games":len(raw),"eligible_games":sum(q[4] is not None for q in raw),
        "training_pairs":n,"held_pairs":m,"tapes_per_branch":3,"held_grouping":"board offset modulo five","arms":diag}
    report["trained_heads"]=nets
    save(a.output,report);print("neural fit",report["fit_diagnostics"],flush=True)
    return models,diag
