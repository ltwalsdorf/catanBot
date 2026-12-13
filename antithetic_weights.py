"""Fit a shared move-policy update from matched signed perturbations."""
from copy import deepcopy
from math import exp
from random import Random
import numpy as np
from planning_winning_offer import parameters,read_snake,read_premium,read_counter,read_defense,read_monopoly
from train_planning_v2 import paired,scores

SEED=13811703
RADIUS=.208
REGIMES=("mixed","strict","mirror")
WEIGHTS=np.asarray((.62,.20,.18))
AXES={
    "city-production":{"parameters.production":.85,"parameters.diversity":-.56,"parameters.city_resources":.80},
    "road-capital":{"parameters.road_value":.92,"parameters.road_reserve":-.82,"parameters.road_award":.85},
    "development":{"parameters.buy_value":.94,"parameters.army":.85},
    "market-pricing":{"parameters.trade":.78,"parameters.trade_rival":-.57,
                      "trade_premium.premium":.82,"trade_premium.opening":.74,"trade_premium.minimum":-.47},
    "defensive-friction":{"trade_defense.loss":.19,"counteroffer.risk":.95,"trade_premium.protection":.75},
    "robber-conversion":{"parameters.robber":.93,"monopoly.conversion":.68,"monopoly.patience":-.69},
    "draft-portfolio":{"snake.forecast":.55,"snake.synergy":.80,"snake.city":-.55,"snake.port":.88}
}
SCOPES={"parameters":parameters,"snake":read_snake,"trade_premium":read_premium,
        "counteroffer":read_counter,"trade_defense":read_defense,"monopoly":read_monopoly}

def matrix():
    rnd=Random(SEED)
    flip=[rnd.choice((-1,1)) for _ in AXES]
    return np.asarray([[-s if (i&j).bit_count()%2 else s for j,s in enumerate(flip,1)] for i in range(8)])

def config(base,coordinates):
    ans=deepcopy(base)
    for (name,axis),z in zip(AXES.items(),coordinates,strict=True):
        if not -.335<=z<=.335:raise ValueError(f"Out of trust region: {name}")
        for key,q in axis.items():
            a,b=key.split(".")
            v=base[a][b]*exp(z*q)
            if key=="trade_defense.loss":v=min(15.,v)
            ans[a][b]=round(v,7)
    for k,validate in SCOPES.items():validate(ans[k])
    if (ans["architecture"],ans["commit_finish"],ans["winning_offer"])!=(
            base["architecture"],base["commit_finish"],base["winning_offer"]):
        raise AssertionError("The certified finish layers cannot move")
    return ans

def population(base):
    return [(f"d{i}:{sign:+d}",config(base,RADIUS*sign*row))
            for i,row in enumerate(matrix()) for sign in (-1,1)]

def gradient(panels,bootstrap=650):
    H=matrix()
    win=[];point=[]
    for r in REGIMES:
        raw=panels[r]
        ctx=()
        fw=[];fv=[]
        for i in range(len(H)):
            add=np.asarray(raw[f"d{i}:+1"],dtype=float)
            sub=np.asarray(raw[f"d{i}:-1"],dtype=float)
            ids=tuple(add[:,0])
            if (ctx and ctx!=ids) or not np.array_equal(add[:,0],sub[:,0]) or (add[:,2]!=4).any() or (sub[:,2]!=4).any():
                raise ValueError("Unpaired perturbation panels")
            if (add[:,3]!=0).any() or (sub[:,3]!=0).any():raise ValueError("Unfinished fitting games")
            ctx=ids
            fw.append((add[:,1]-sub[:,1])/4/(2*RADIUS))
            fv.append((add[:,4]-sub[:,4])/4/(2*RADIUS))
        win.append(np.asarray(fw));point.append(np.asarray(fv))
    def project(rows):return np.mean(H*rows.mean(axis=1)[:,None],axis=0)
    def compute(weight,shaping):
        terms=[a+shaping*b for a,b in zip(win,point)]
        mean=sum(t*project(xs) for t,xs in zip(weight,terms))
        rng=np.random.default_rng(SEED+399)
        boot=[]
        for i in range(bootstrap):
            boot.append(sum(t*project(xs[:,rng.integers(0,xs.shape[1],xs.shape[1])])
                            for t,xs in zip(weight,terms)))
        se=np.std(boot,axis=0,ddof=1)
        # Damp noisy coordinates instead of selecting lucky populations.
        ratio=mean**2/(mean**2+se**2+1.e-7)
        estimate=mean*(.12+.88*ratio)
        direction=estimate/max(1.e-8,max(abs(estimate)))
        return dict(raw=mean.tolist(),board_bootstrap_se=se.tolist(),shrunk=estimate.tolist(),
                    direction=direction.tolist(),per_regime={k:project(xs).tolist() for k,xs in zip(REGIMES,terms)})
    return {"primary_shaped":compute(WEIGHTS,.017),"balanced_win":compute(WEIGHTS,0.),
            "mixed_win":compute((1.,0.,0.),0.)}

def proposals(base,derivatives):
    plans=[("mild","primary_shaped",.108),("medium","primary_shaped",.200),
           ("long","primary_shaped",.310),("win","balanced_win",.208),
           ("mixed-only","mixed_win",.208)]
    out=[];seen=set()
    for name,key,step in plans:
        coordinates=np.asarray(derivatives[key]["direction"])*step
        if not np.any(abs(coordinates)>1.e-6):continue
        c=config(base,coordinates)
        sig=tuple((block,tuple(c[block].items())) for block in SCOPES)
        if sig in seen:continue
        seen.add(sig);out.append((name,c,coordinates.tolist()))
    return out

def ranking(proposals,rows):
    result={}
    for name,_,coordinates in proposals:
        q={r:paired(rows[r][name],rows[r]["incumbent"]) for r in REGIMES}
        vp={r:scores(rows[r][name])["mean_vp"]-scores(rows[r]["incumbent"])["mean_vp"] for r in REGIMES}
        gain=min(x["gain"] for x in q.values())
        fitness=sum(w*(q[r]["gain"]+.010*vp[r]) for w,r in zip(WEIGHTS,REGIMES))+.26*min(0.,gain)
        eligible=(q["mixed"]["gain"]>=.004 and q["mirror"]["gain"]>=-.038 and gain>=-.064
                  and not any(scores(rows[r][m])["unfinished"] for r in REGIMES for m in (name,"incumbent")))
        result[name]={**q,"mean_point_gain":vp,"fitness":fitness,"eligible":eligible,"coordinates":coordinates}
    return result
