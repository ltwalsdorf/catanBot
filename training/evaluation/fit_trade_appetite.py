"""Collect legal shadow quotes and fit their response, grouped by original board."""
from copy import deepcopy
from itertools import combinations_with_replacement
from random import Random
from run import Simulation
from simulator import Action,bundle
from planning_trade_appetite import FEATURES,HISTORY,History,features,policy
import train_discard_horizon as runner
import validate_strong as standard
from time import perf_counter

ALT=None
BUNDLES={n:tuple(bundle(r) for r in combinations_with_replacement(range(5),n)) for n in (2,3)}

def init(root,control,graph,alternate):
    global ALT
    ALT=alternate
    runner.policy=policy
    runner.init(root,control,graph)

def public_probe(sim,buyer,give,take):
    g=sim.game
    bot=sim.bots[buyer]
    idx=len(g.events)
    prior=g.offer,g.responses,g.accepted
    g.validate(Action("offer",(buyer,give,take)))
    try:
        g.trade("offer",(buyer,give,take),g.active)
        v=g.view(sim.offsets[buyer])
        if Action("accept") not in v.actions:
            return 0,0
        raw=getattr(bot,"bot",bot)
        model=getattr(raw,"model",None)
        ref=deepcopy(bot,{id(model):model} if model is not None else {})
        if hasattr(ref,"observe"):
            ref.observe(next(g.resource_views(idx,[buyer])))
        a=ref.choose(v)
        g.validate(a)
        return 1,int(a.kind=="accept")
    finally:
        g.offer,g.responses,g.accepted=prior
        del g.events[idx:]

def source(job):
    seed,offset,seller,mode=job
    seats=runner.seats_for(runner._INCUMBENT,seed,seller,standard.ORDERS[offset%6])
    rivals=[p for p in range(4) if p!=seller]
    if mode=="mixed_strict":
        for i in (offset%3,(offset+1)%3):
            p=rivals[i];seats[p]=runner.Conservative(seats[p])
    elif mode=="alternate":
        for i,p in enumerate(rivals):
            seats[p]=policy(seed*4+p,p,ALT[(offset+i)%len(ALT)])
    sim=Simulation(seed,seats,resource_observers=True)
    hist=History(); rng=Random(seed*4+seller); result=[]; last=-1
    for _ in range(20000):
        g=sim.game
        if g.winner is not None:return [seed,offset,seller,mode,result]
        start=len(g.events)
        bot,v=sim.decision()
        if (v.seat==seller and v.turn!=last and 12<=v.turn<=108 and
                v.offer is None and v.phase=="main" and Action("offer") in v.actions):
            last=v.turn
            own=[r for r,k in enumerate(v.hand) if k]
            targets=[p for p in rivals if v.hand_sizes[p]>=2]
            # Use the existing bot's legally generated market terms for half
            # the probes, and blind publicly feasible proposals for the rest.
            pr=[]
            if targets and rng.random()<.68:
                for p in targets:
                    for r in own:
                        if rng.random()<.28:
                            ranked=sorted(bot.premium_options(v,p,r,None,True),reverse=True)[:2]
                            pr.extend((p,r,t) for _,t in ranked)
                if pr:
                    p,r,t=rng.choice(pr)
                    give=tuple(int(k==r) for k in range(5))
                    a,y=public_probe(sim,p,give,t)
                    result.append([v.turn,p,list(give),list(t),features(v,hist,p,seller,give,t),a,y,"inherited"])
                p=rng.choice(targets)
                r=rng.choice(own)
                n=3 if rng.random()<.34 and v.hand_sizes[p]>=3 else 2
                choices=[t for t in BUNDLES[n] if not t[r]]
                t=rng.choice(choices)
                give=tuple(int(k==r) for k in range(5))
                a,y=public_probe(sim,p,give,t)
                result.append([v.turn,p,list(give),list(t),features(v,hist,p,seller,give,t),a,y,"blind"])
        action=bot.choose(v)
        sim.advance(action)
        hist.update(g.events[start:])
    raise RuntimeError("Unfinished appetite source game")

MODES=("ordinary","mixed_strict","alternate")

def fit(pool,a,report,calibration,save):
    import numpy as np
    paths={(r[0],r[2]):r for r in report.get("appetite_raw",[])}
    jobs=((base+i,i,seller,mode) for mode,(base,count) in calibration.items()
          for i in range(count) for seller in range(4) if (base+i,seller) not in paths)
    for j,r in enumerate(pool.map(source,jobs,chunksize=2),1):
        paths[r[0],r[2]]=r
        if j%96==0:
            report["appetite_raw"]=[paths[k] for k in sorted(paths)]
            save(a.output,report)
            print("Appetite source games",len(paths),flush=True)
    report["appetite_raw"]=[paths[k] for k in sorted(paths)]
    def collect(match):
        return [(d,r[3]) for r in paths.values() if match(r[1],r[3]) for d in r[4]]
    train=collect(lambda i,m:m!="alternate" and i%5)
    held={}
    for m in MODES:
        held[m]=collect(lambda i,mode:mode==m and (m=="alternate" or i%5==0))
    def pack(rows):
        x=np.asarray([d[4] for d,_ in rows],dtype=float).reshape(-1,len(FEATURES))
        y=np.asarray([d[6] for d,_ in rows],dtype=float)
        possible=np.asarray([d[5] for d,_ in rows],dtype=bool)
        source=np.asarray([d[7]=="inherited" for d,_ in rows],dtype=bool)
        return x,y,possible,source
    x,y,_,inherited=pack(train)
    held={k:pack(v) for k,v in held.items()}
    report["training_probes"]=len(y)
    report["positive_training_probes"]=int(y.sum())
    if len(y)<80 or y.sum()<10 or any(len(t[1])<60 for t in held.values()):
        report["fit"]={"reason":"insufficient positive observations","fit_probes":len(y),"fit_positive":int(y.sum()),
                        "held_counts":{k:[len(z[1]),int(z[1].sum())] for k,z in held.items()}}
        save(a.output,report)
        return [],()
    def predict(z):return 1/(1+np.exp(-np.clip(z,-30,30)))
    scales=np.maximum(.09,np.sqrt(np.mean(x*x,axis=0)))
    wt=np.where(inherited,1.,.40)
    models={}
    for l in (.006,.03,.12):
        for kind in ("context","history"):
            used=[j for j in range(len(FEATURES)) if kind=="history" or j not in HISTORY]
            X=x[:,used]/scales[used]
            reg=l*wt.sum()*np.eye(len(used))
            reg[0,0]=.001*wt.sum()
            b=np.zeros(len(used)); b[0]=-2.
            for _ in range(22):
                p=predict(X@b)
                grad=X.T@(wt*(p-y))+reg@b
                hess=X.T@(X*(wt*p*(1-p))[:,None])+reg
                step=np.linalg.solve(hess,grad)
                b-=step/max(1.,float(np.max(np.abs(step)))/1.5)
            beta=np.zeros(len(FEATURES));beta[used]=b/scales[used]
            metrics={}
            for m,(hx,hy,possible,was_inherited) in held.items():
                pred=predict(hx@beta)
                errors=(pred-hy)**2
                cross=-hy*np.log(pred)-(1-hy)*np.log(1-pred)
                metrics[m]={"probes":len(hy),"accepted":int(hy.sum()),"affordable":int(possible.sum()),
                            "brier":float(errors.mean()),"log_loss":float(cross.mean()),
                            "brier_affordable":float(errors[possible].mean()) if possible.any() else None,
                            "brier_inherited":float(errors[was_inherited].mean()) if was_inherited.any() else None}
            fitness=sum(w*metrics[k]["log_loss"] for k,w in zip(MODES,(.5,.20,.30)))
            models[kind,l]={"weights":[round(float(n),8) for n in beta],"fitness":fitness,"held":metrics}
    c=min((m for m in models if m[0]=="context"),key=lambda m:models[m]["fitness"])
    # Both objectives are fitted on training rows only. A history step must
    # generalize on new boards and on the unreused, different policy lineups.
    rated=sorted((m for m in models if m[0]=="history"),key=lambda m:models[m]["fitness"])
    selected=[]
    for m in rated:
        r=models[m];base=models[c]
        if (r["fitness"]+0.0008<base["fitness"] and
                r["held"]["alternate"]["log_loss"]<=base["held"]["alternate"]["log_loss"]+.0005 and
                r["held"]["ordinary"]["log_loss"]<=base["held"]["ordinary"]["log_loss"]+.0005):
            selected.append((f"history-{m[1]}",r["weights"]))
    report["fit"]={"fit_probes":len(y),"fit_positive":int(y.sum()),"features":FEATURES,
                   "models":{f"{k}-{l}":x for (k,l),x in models.items()},"reference":f"{c[0]}-{c[1]}",
                   "selected":[k for k,_ in selected]}
    save(a.output,report)
    print("Appetite calibrated",report["fit"],flush=True)
    return selected[:1],models[c]["weights"]
