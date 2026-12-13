"""Fit next-turn Knight behavior from public solo observation logs."""
from run import Simulation
from planning_army_forecast import FEATURES,AGE,PublicDev,features,policy,pool
import train_discard_horizon as runner
import validate_strong as standard

ALT=None
MODES=("ordinary","strict","alternate")

def init(root,control,graph,alternate):
    global ALT
    ALT=alternate
    runner.policy=policy
    runner.init(root,control,graph)

def source(job):
    seed,offset,seat,mode=job
    seats=runner.seats_for(runner._INCUMBENT,seed,seat,standard.ORDERS[offset%6],mode=="strict")
    rivals=[p for p in range(4) if p!=seat]
    if mode=="alternate":
        for i,p in enumerate(rivals):
            seats[p]=policy(seed*4+p,p,ALT[(offset+i)%len(ALT)])
    sim=Simulation(seed,seats,resource_observers=True)
    game=sim.game;hist=PublicDev();pending={};played=set();rows=[];first=-1
    for _ in range(20000):
        now=game.turn
        for due,(_p,x,other) in tuple(pending.items()):
            if due<now or game.winner is not None:
                if due<=now:rows.append([due,_p,x,other,int(due in played)])
                del pending[due]
        if game.winner is not None:return [seed,offset,seat,mode,rows]
        bot,v=sim.decision()
        if v.seat==seat and v.phase=="roll" and now!=first and 12<=now<=132:
            first=now
            unseen=pool(v,hist)
            # Rotate the sampled next opponent per own turn, to avoid
            # artificially tripling correlated snapshots in each table.
            d=1+(seed+seat+now//4)%3
            p=(seat+d)%4
            if v.development_sizes[p] and unseen["knight"]:
                x=features(v,hist,p,unseen)
                x=tuple(round(t,7) for t in x)
                pending[now+d]=p,x,int(x[12] or x[13]>=.5)
        start=len(game.events)
        a=bot.choose(v)
        if a.kind=="knight":played.add(now)
        sim.advance(a)
        hist.update(game.events[start:])
    raise RuntimeError("Unfinished army-forecast source")

def fit(pool_,a,report,calibration,save):
    import numpy as np
    store={(r[0],r[2]):r for r in report.get("forecast_raw",[])}
    jobs=((s+i,i,seat,mode) for mode,(s,n) in calibration.items() for i in range(n)
          for seat in range(4) if (s+i,seat) not in store)
    for j,r in enumerate(pool_.map(source,jobs,chunksize=2),1):
        store[r[0],r[2]]=r
        if j%96==0:
            report["forecast_raw"]=[store[k] for k in sorted(store)]
            save(a.output,report)
            print("Army forecast source games",len(store),flush=True)
    report["forecast_raw"]=[store[k] for k in sorted(store)]
    def gather(condition):
        data=[row for r in store.values() if condition(r[1],r[3]) for row in r[4]]
        return (np.asarray([d[2] for d in data]).reshape(-1,len(FEATURES)),
                np.asarray([d[4] for d in data]),np.asarray([d[3] for d in data],dtype=bool))
    X,y,_=gather(lambda i,m:i%5 and m!="alternate")
    held={m:gather(lambda i,s:s==m and (m=="alternate" or i%5==0)) for m in MODES}
    report["fit_counts"]={"source_games":len(store),"examples":len(y),"positive":int(y.sum()),
       "held":{m:{"examples":len(y),"positive":int(y.sum()),"army_relevant":int(v.sum())} for m,(_,y,v) in held.items()}}
    if len(y)<200 or y.sum()<45 or any(len(h[1])<75 for h in held.values()):
        save(a.output,report)
        return [],()
    def predict(z):return 1/(1+np.exp(-np.clip(z,-30,30)))
    def eval_(fun):
        result={}
        for m,(xx,yy,army) in held.items():
            p=np.clip(fun(xx),1e-6,1-1e-6)
            b=(p-yy)**2
            l=-yy*np.log(p)-(1-yy)*np.log(1-p)
            result[m]={"brier":float(np.mean(b)),"log_loss":float(np.mean(l)),
                       "relevant_brier":float(np.mean(b[army])) if army.any() else None,
                       "relevant_log_loss":float(np.mean(l[army])) if army.any() else None}
        rank=sum(w*(.64*result[m]["log_loss"]+.36*(result[m]["relevant_log_loss"] or result[m]["log_loss"]))
                 for m,w in zip(MODES,(.50,.19,.31)))
        return result,rank
    models={}
    evals,rank=eval_(lambda x:.55*x[:,1])
    models["mechanical"]={"held":evals,"fitness":rank}
    scale=np.maximum(.09,np.sqrt(np.mean(X*X,axis=0)))
    for mode,used in (("deck",(0,1,2)),("tactical",tuple(i for i in range(len(FEATURES)) if i not in AGE)),
                      ("age-and-tactical",tuple(range(len(FEATURES))))):
        for ridge in (.004,.020,.085):
            xx=X[:,used]/scale[list(used)]
            reg=np.eye(len(used))*len(y)*ridge
            reg[0,0]=.0006*len(y)
            b=np.zeros(len(used))
            for _ in range(20):
                p=predict(xx@b)
                d=np.linalg.solve(xx.T@(xx*(p*(1-p))[:,None])+reg,xx.T@(p-y)+reg@b)
                b-=d/max(1.,float(np.max(np.abs(d)))/1.5)
            beta=np.zeros(len(FEATURES))
            beta[list(used)]=b/scale[list(used)]
            ev,rank=eval_(lambda x:predict(x@beta))
            models[f"{mode}:{ridge}"]={"weights":[round(float(i),8) for i in beta],"held":ev,"fitness":rank}
    ref=min((k for k in models if k=="mechanical" or k.startswith("deck:")),key=lambda k:models[k]["fitness"])
    anchor=models[ref]
    valid=[]
    for k,r in models.items():
        if k=="mechanical" or k.startswith("deck:"):continue
        if r["fitness"]+.002<anchor["fitness"] and all(r["held"][m]["log_loss"]<=anchor["held"][m]["log_loss"]+.002
                                                       for m in ("ordinary","alternate")):
            valid.append(k)
    valid.sort(key=lambda k:models[k]["fitness"])
    report["fit"]={"reference":ref,"models":models,"qualified":valid}
    save(a.output,report)
    print("Army forecast fit",report["fit_counts"],ref,[(v,models[v]["fitness"]) for v in valid],flush=True)
    return [(v.replace(":","-"),models[v]["weights"]) for v in valid[:1]],()
