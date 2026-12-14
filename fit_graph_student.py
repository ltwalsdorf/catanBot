"""Distill the exact champion at legal geometry decisions on fresh games."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from fit_dense_value import CONTROL,PIN
from planning_graph_student import DIM,WIDTH,NODE,menu,context,vector
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as runner
import validate_strong as standard

SOURCES=((17607000,48,"mixed"),(17608000,48,"strict"))


def collect(job):
    from train_discard_horizon import _INCUMBENT
    seed,i,p,regime=job
    sim=Simulation(seed,runner.seats_for(_INCUMBENT,seed,p,standard.ORDERS[i%6],regime=="strict"),resource_observers=True)
    rnd=Random(seed*4+p+0x5CAE21)
    records=[]
    for _ in range(20000):
        if sim.game.winner is not None:break
        bot,v=sim.decision()
        locked=bool(getattr(bot,"cert_queue",()) and bot.cert_turn==v.turn and bot.cert_queue[0] in v.actions)
        a=bot.choose(v)
        if v.seat==p:
            ranked=menu(bot,v,a,locked)
            if ranked:
                alts=list(ranked[:4])
                if len(ranked)>4:alts.append(rnd.choice(ranked[4:]))
                ctx=context(v)
                records.append((v.turn,v.phase,a.kind,vector(v,a,ctx),[(gap,vector(v,b,ctx)) for gap,b in alts]))
        sim.advance(a)
    assert sim.game.winner is not None
    return (seed,i,p,regime,records)


def tensor(rows):
    xs=[];ys=[];ws=[];meta=[]
    for seed,i,p,reg,records in rows:
        for case,(turn,phase,kind,a,bs) in enumerate(records):
            for gap,b in bs:
                xs.append((a,b));ys.append(gap);ws.append(1/max(1,len(records))/len(bs))
                meta.append((seed,p,i%6,int(reg=="strict"),turn,int(phase.startswith("setup")),("road","settlement","city").index(kind),case))
    # Fixed-point stored inputs are exactly the inputs to fitting.
    return np.rint(np.array(xs)*10000).astype("int16"),np.array(ys,dtype="float32"),np.array(ws),np.array(meta,dtype="int32")


def fit(X,T,w,messages,seed):
    a=X.astype("float64")/10000
    if not messages:a[:,:,NODE*2:NODE*5]=0
    u,t=a[:,0],a[:,1]
    w=w/w.sum()
    def unpack(z):
        return z[:DIM*WIDTH].reshape(DIM,WIDTH),z[-2*WIDTH:-WIDTH],z[-WIDTH:]
    def f(z):
        M,b,h=unpack(z)
        s=np.tanh(u@M+b);r=np.tanh(t@M+b)
        q=(s-r)@h
        e=-w*expit(-q)
        g=(s-r).T@e
        ds=(e[:,None]*h)*(1-s*s)
        dr=(-e[:,None]*h)*(1-r*r)
        gradient=np.concatenate(((u.T@ds+t.T@dr).ravel(),(ds+dr).sum(axis=0),g))
        return float(w@np.logaddexp(0,-q)+.001*np.dot(z,z)),gradient+.002*z
    rnd=np.random.default_rng(seed)
    sol=minimize(f,rnd.normal(0,.13,DIM*WIDTH+2*WIDTH),jac=True,method="L-BFGS-B",
                 options={"maxiter":96,"ftol":1e-8})
    M,b,h=unpack(sol.x)
    pack=dict(w=M.T.round(8).tolist(),b=b.round(8).tolist(),out=h.round(8).tolist(),
              messages=messages,mix=1.,floor=.04,guard=2.)
    o=T.astype("float64")/10000
    if not messages:o[:,:,NODE*2:NODE*5]=0
    scores=(np.tanh(o[:,0]@M+b)-np.tanh(o[:,1]@M+b))@h
    return pack,scores,dict(iterations=int(sol.nit),objective=float(sol.fun))


def stats(s,g,m):
    close=g>=-1.
    groups={}
    for pred,row in zip(s,m):
        key=(int(row[0]),int(row[1]),int(row[-1]))
        groups[key]=min(groups.get(key,float("inf")),pred)
    return dict(pairs=len(s),close_pairs=int(close.sum()),accuracy=float(np.mean(s>0)),
                close_accuracy=float(np.mean(s[close]>0)),log_loss=float(np.mean(np.logaddexp(0,-s))),
                top_choice_accuracy=float(np.mean(np.array(list(groups.values()))>0)),contexts=len(groups))


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("pages","output","data"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    cfg=json.loads(raw)
    roster={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    jobs=[(seed+i,i,p,mode) for seed,n,mode in SOURCES for i in range(n) for p in range(4)]
    if not a.data.exists():
        with ProcessPoolExecutor(max_workers=a.workers,initializer=runner.init,
            initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
            rows=[]
            for i,r in enumerate(pool.map(collect,jobs,chunksize=2),1):
                rows.append(r)
                if i%96==0:print("Complete source games",i,flush=True)
        assert all(Counter((i%6,p) for _,i,p,m,_ in rows if m==reg)==Counter({(i,p):8 for i in range(6) for p in range(4)})
                   for reg in ("mixed","strict"))
        x,g,w,m=tensor(rows)
        assert len({(r[0],r[1]) for r in m})==len(jobs)
        np.savez_compressed(a.data,geometry=x,teacher_gap=g,game_weights=w,index=m)
    with np.load(a.data,allow_pickle=False) as z:x,g,w,m=(z[k] for k in ("geometry","teacher_gap","game_weights","index"))
    # Use 12 fully balanced held boards per regime, taking the first two
    # six-permutation blocks independent of outcomes.
    held=(m[:,0]%1000)<12
    assert len(set(m[held,0]))==24 and not (set(m[held,0])&set(m[~held,0]))
    heads={}
    for label,enabled in (("relation",True),("local",False)):
        pack,s,training=fit(x[~held],x[held],w[~held],enabled,17607441)
        k=m[held];h=g[held]
        heads[label]=dict(pack=pack,fit=training,held=stats(s,h,k),
            by_regime={key:stats(s[k[:,3]==i],h[k[:,3]==i],k[k[:,3]==i]) for i,key in enumerate(("mixed","strict"))})
        print(label,heads[label]["held"],flush=True)
    save(a.output,dict(incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),heads=heads,
                       source_games=len(jobs),sources=SOURCES,held_boards=24,training_boards=72,
                       dataset_sha256=sha256(a.data.read_bytes()).hexdigest()))
if __name__=="__main__":main()
