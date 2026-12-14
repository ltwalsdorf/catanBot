"""Estimate a balanced common descent direction across matched opponent regimes."""
from copy import deepcopy
from itertools import product
from math import exp
import numpy as np
from planning_winning_offer import parameters,read_snake,read_premium,read_counter,read_defense
AXES=(
    {"parameters.production":.75,"parameters.diversity":-.54,"snake.city":.75},
    {"parameters.road_value":.85,"parameters.road_reserve":-.70,"parameters.road_award":.72},
    {"parameters.buy_value":.92,"parameters.army":.68,"parameters.city_resources":-.35},
    {"trade_premium.opening":.78,"trade_premium.minimum":.48,"trade_premium.protection":.40,
     "parameters.trade_rival":.65,"counteroffer.risk":.45},
)
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)
EPS=.235
REGIMES=("mix","strict","mirror")

def apply(base,coords):
    c=deepcopy(base)
    if len(coords)!=4 or any(not -.36<=z<=.36 for z in coords):raise ValueError("Invalid gradient displacement")
    for axis,d in zip(AXES,coords):
        for key,k in axis.items():
            region,field=key.split(".")
            c[region][field]=round(base[region][field]*exp(float(d)*k),8)
    for k,fn in (("parameters",parameters),("snake",read_snake),("trade_premium",read_premium),
                 ("counteroffer",read_counter),("trade_defense",read_defense)):
        fn(c[k])
    assert all(c[k]==base[k] for k in ("architecture","commit_finish","winning_offer"))
    return c

def population(base):
    return {f"axis{i}:{sign}":apply(base,EPS*sign*h) for i,h in enumerate(H) for sign in (-1,1)}

def matched(x,y):
    a,b=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if a.shape!=b.shape or not np.array_equal(a[:,0],b[:,0]) or any((z[:,2]!=4).any() or (z[:,3]!=0).any() for z in (a,b)):
        raise ValueError("Unmatched or unfinished gradient games")
    return (a[:,1]-b[:,1])/(8*EPS)

def directions(rows):
    gs=[];ses=[]
    rng=np.random.default_rng(19747875)
    for case in REGIMES:
        d=np.asarray([matched(rows[case][f"axis{i}:1"],rows[case][f"axis{i}:-1"]) for i in range(4)])
        projected=d.T@H/4
        g=projected.mean(axis=0)
        sigma=np.std([projected[rng.integers(len(projected),size=len(projected))].mean(axis=0)
                      for _ in range(300)],axis=0,ddof=1)
        gs.append(g);ses.append(sigma)
    gs=np.asarray(gs);ses=np.asarray(ses)
    # Shrink uncertainties per coordinate with a shared scale before choosing
    # direction, instead of interpreting a single noisy stratum as decisive.
    shrink=np.mean(abs(gs),axis=0)**2/(np.mean(abs(gs),axis=0)**2+np.mean(ses**2,axis=0)+.00001)
    reg=gs*(.28+.72*shrink)
    pooled=np.array([.6,.25,.15])@reg
    candidates=[np.array(v,dtype=float)/4 for v in product(range(-4,5),repeat=4) if max(map(abs,v))==4]
    candidates=[v/np.linalg.norm(v) for v in candidates]
    def score(v):
        projected=reg@v
        noise=float(np.linalg.norm(np.mean(ses,axis=0)*v))
        return .28*float(np.mean(projected))+.72*float(np.min(projected))-.18*noise
    robust=max(candidates,key=score)
    cap=lambda m:(m/max(1.e-9,max(abs(m)))).tolist()
    return {"mean":gs.tolist(),"stderr":ses.tolist(),"shrunk":reg.tolist(),
            "balanced":cap(robust),"pooled":cap(pooled),"balanced_objective":score(robust),
            "balanced_projection":(reg@robust).tolist(),
            "pooled_projection":(reg@(pooled/max(1.e-9,np.linalg.norm(pooled)))).tolist()}
