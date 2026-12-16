"""Board-held logistic fits for a rival's first and second remaining visits."""
from collections import Counter
from planning_finish_hazard import first_visit,vector,policy,FEATURES,probabilities
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

core.policy=policy

def sample(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game
    views=[];seen=set()
    for _ in range(18000):
        if g.winner is not None:
            return [seed,i,focal,strict,g.winner,g.turn,views]
        if g.phase in ("roll","main","robber") and (g.turn,g.phase) not in seen:
            seen.add((g.turn,g.phase))
            # Public features plus the observing seat’s own known score; targets are opponents.
            v=g.view(seat=focal)
            if g.turn%2==0 or g.phase=="robber":
                for p in range(4):
                    if p==focal or v.scores[p]<5:continue
                    first=first_visit(g.active,p,g.turn)
                    views.append([g.turn,g.phase,p,first,[round(x,5) for x in vector(v,p)]])
        b,v=sim.decision();sim.advance(b.choose(v))
    raise RuntimeError("Unfinished hazard fitting game")

def fit(pool,a,report):
    import numpy as np
    raw={(r[0],r[2]):r for r in report.get("rollout_samples",[])}
    jobs=((s+i,i,f,strict) for s,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.rollout_boards) for f in range(4) if (s+i,f) not in raw)
    for n,r in enumerate(pool.map(sample,jobs,chunksize=2),1):
        raw[r[0],r[2]]=r
        if n%64==0:
            report["rollout_samples"]=list(raw.values());save(a.output,report)
            print("finish forecast source games",len(raw),"/",a.rollout_boards*8,flush=True)
    rows=[raw[k] for k in sorted(raw)]
    report["rollout_samples"]=rows
    def data(held):
        x=[];y=[];samples=[]
        for _,i,f,strict,winner,turn,views in rows:
            if (i%5==0)!=held:continue
            for _,phase,p,first,z in views:
                x.append(z); y.append((winner==p and turn<=first,winner==p and turn<=first+4))
                samples.append((.74 if strict else 1.)*(1.3 if phase=="robber" else 1.))
        return np.array(x),np.array(y,dtype=float),np.array(samples)
    x,y,s=data(False); hx,hy,hs=data(True)
    assert y[:,0].sum()>4 and hy[:,0].sum()>1
    def optimize(columns):
        z=x[:,columns]
        n=z.shape[1]
        reg=np.eye(n)*.0020;reg[0,0]=.00005
        out=[]
        for goal in range(2):
            k=np.zeros(n)
            for _ in range(36):
                p=1/(1+np.exp(-np.clip(z@k,-24,24)))
                w=s*p*(1-p)/s.sum()
                curvature=z.T@(z*w[:,None])+reg
                grad=z.T@((p-y[:,goal])*s)/s.sum()+reg@k
                adj=np.linalg.solve(curvature,grad)
                k-=np.clip(adj,-1.,1.)
                if np.linalg.norm(adj)<1e-7:break
            full=np.zeros(x.shape[1]);full[np.array(columns)]=k
            out.append(np.round(full,7).tolist())
        return out
    result={"score-only":optimize([0,1,2,3,4]),"full":optimize(list(range(x.shape[1])))}
    held={}
    for name,w in result.items():
        pp=np.array([probabilities(w,z) for z in hx])
        held[name]={"brier":np.average((pp-hy)**2,axis=0,weights=hs).tolist(),
                    "mean_predicted":np.average(pp,axis=0,weights=hs).tolist()}
    report["fit_diagnostics"]={"features":list(FEATURES),"games":len(rows),"train":len(x),"held":len(hx),
        "held_positive":hy.sum(axis=0).astype(int).tolist(),"held_rates":np.average(hy,axis=0,weights=hs).tolist(),
        "held_models":held,"one_visit_definition":"up to end of next target visit, current visit if target active",
        "competing_events":"Other seats winning before target deadline remain negative examples"}
    report["learned_weights"]=result
    print("Hazard fit",len(x),len(hx),held,flush=True);save(a.output,report)
    return result
