"""Train next-own-turn resource forecasts on normal-dice simulated games."""
from dataclasses import replace
import numpy as np
from planning_monopoly_clock import PublicFlow,features,adjust_features
from planning_monopoly import take_count
from run import Simulation
import train_discard_horizon as runner
import validate_strong as standard

def trace(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,runner.seats_for(runner._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),
                   resource_observers=True)
    g=sim.game;flow=PublicFlow(focal);last=-1;pending=None;rows=[]
    for _ in range(20000):
        if g.winner is not None:return [seed,i,focal,strict,rows]
        b,v=sim.decision()
        if v.seat==focal and g.active==focal and v.phase=="main" and v.offer is None and v.turn!=last:
            if pending is not None and v.turn==pending[0]+4:
                rows.append([*pending,[take_count(v,r) for r in range(5)]])
            last=v.turn;pending=None
            mature=any(k=="monopoly" and t<v.turn for k,t in v.development)
            # Follow the same sampled time schedule whether resource totals
            # will be high or low. Mature card windows are always retained.
            if 3<=v.scores[focal]<8 and max(v.scores)<9 and (mature or ((v.turn//4+i)%3==0 and len(rows)<8)):
                x=[[round(a,7) for a in features(v,flow,r)] for r in range(5)]
                pending=[v.turn,mature,[take_count(v,r) for r in range(5)],x]
        if v.seat==focal:
            v=replace(v,actions=tuple(a for a in v.actions if a.kind!="monopoly"),
                      development=tuple((k,t) for k,t in v.development if k!="monopoly"))
        a=b.choose(v)
        if v.seat==focal:assert a.kind!="monopoly"
        start=len(g.events);sim.advance(a)
        flow.update(next(g.resource_views(start,(focal,))).events)
    raise ValueError("Unfinished forecast source game")

def dataset(rows,mode,held):
    data=[]
    for seed,i,focal,strict,ss in rows:
        if (i%4==0)!=held:continue
        for _,m,stock,x,y in ss:
            for base,v,target in zip(stock,x,y):
                data.append((adjust_features(v,mode),base,target,strict,m))
    return list(map(np.asarray,zip(*data)))

def metrics(pred,base,target,strict,mature):
    d={}
    for name,mask in (("all",np.ones(len(base),dtype=bool)),("mixed",~strict),
                      ("strict",strict),("mature",mature),("rich",base>=5)):
        if not mask.any():
            d[name]={"n":0};continue
        truth=target[mask];estimate=pred[mask];b=base[mask]
        def mse(q):return float(np.mean((q-truth)**2))
        # Simple public heuristic: high stock mean-reverts and gross public
        # production only partly survives spend. Fitted model must also beat it.
        d[name]={"n":int(mask.sum()),"mse":mse(estimate),"persist_mse":mse(b),
                 "mae":float(np.mean(np.abs(estimate-truth)))}
    return d

def fit(pool,a,report,calibration,save):
    jobs=[(seed+i,i,p,strict) for seed,n,strict in calibration.values() for i in range(n) for p in range(4)]
    rows=report.get("clock_raw",[]);seen={(r[0],r[2]) for r in rows}
    for j,r in enumerate(pool.map(trace,(q for q in jobs if (q[0],q[2]) not in seen),chunksize=2),1):
        rows.append(r)
        if j%80==0:
            report["clock_raw"]=rows;save(a.output,report)
            print("monopoly forecast games",len(rows),"of",len(jobs),flush=True)
    rows.sort(key=lambda r:(r[0],r[2]))
    report["clock_raw"]=rows
    out={};trained={};diag={}
    for name,reg in (("flow",.042),("economy",.072)):
        x,ba,ta,st,ma=dataset(rows,name,False)
        test,base,target,strict,mature=dataset(rows,name,True)
        w=np.where(ma,2.25,1.)*np.where(st,.9,1.)
        # Weighted ridge with regularized interactions and a light intercept prior.
        rms=np.maximum(.14,np.sqrt(np.average(x*x,axis=0,weights=w)))
        z=x/rms
        rr=np.eye(x.shape[1])*reg;rr[0,0]=.008
        beta=np.linalg.solve(z.T@(z*w[:,None])+w.sum()*rr,z.T@(w*(ta-ba)))/rms
        beta=np.round(beta,7)
        pred=np.clip(base+test@beta,0,19)
        m=metrics(pred,base,target,strict,mature)
        heuristic=np.clip(.76*base+1.23*test[:,3]+.30,0,19)
        m["all"]["heuristic_mse"]=float(np.mean((heuristic-target)**2))
        positive=(m["mature"]["n"]>=(1 if a.smoke else 180) and
            m["all"]["mse"]<min(.97*m["all"]["persist_mse"],.985*m["all"]["heuristic_mse"]) and
            m["mature"]["mse"]<.985*m["mature"]["persist_mse"] and
            all(m[x]["mse"]<=1.01*m[x]["persist_mse"] for x in ("strict","mixed","rich")))
        trained[name]=beta.tolist()
        weight_mature=m["mature"].get("mse",m["all"]["mse"])
        diag[name]={"train_observations":len(x),"held":m,"eligible":positive,
                    "fitness":m["all"]["mse"]+.33*weight_mature}
        if positive:out[name]=beta.tolist()
    report["forecast_fit"]={"games":len(rows),"contexts":sum(len(r[4]) for r in rows),"models":diag,
                            "learned_weights":trained,"held_grouping":"board offset modulo four",
                            "focal_monopoly_masked_in_source":True}
    save(a.output,report);print("Held-out Monopoly forecast",report["forecast_fit"],flush=True)
    return out,diag
