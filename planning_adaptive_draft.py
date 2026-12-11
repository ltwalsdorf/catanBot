"""Infer rival opening priorities from their visible draft choices."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import exp, isfinite

from board import NEIGHBORS
from planning_cards import read_cards
from planning_snake import ALL, BLOCK, board_features, legal_mask, pair_value, read_snake
from planning_snake_cards import SnakeCardBot, policy as older_policy
from planning_v2 import parameters
from simulator import SETUP


@dataclass(frozen=True)
class AdaptiveDraft:
    forecast: float
    evidence: float
    robustness: float
    expansion: float
    portfolio: float


def read_adaptive(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(AdaptiveDraft)}:
        raise ValueError("Invalid adaptive draft fields")
    if any(type(y) not in (int,float) or not isfinite(y) or not 0<=y<=6 for y in x.values()):
        raise ValueError("Invalid adaptive draft weights")
    return AdaptiveDraft(**x)


# Pip weight, coverage, city economy, roads, ports.
STYLES=((.25,1.05,.05,.10,.10),(.30,.48,.29,-.03,.05),
        (.27,.68,.0,.29,.10),(.26,1.42,.06,.03,.10),
        (.33,.65,.10,.06,.75))
RADIUS2=tuple(tuple(sorted({q for n in ns for q in NEIGHBORS[n] if q!=i}))
              for i,ns in enumerate(NEIGHBORS))


@lru_cache(maxsize=32768)
def rankings(profiles,first,style):
    pip,coverage,ore,road,port=STYLES[style]
    existing=profiles[first][0] if first is not None else (0,)*5
    def weight(v):
        res,_,ports=profiles[v]
        total=tuple(a+b for a,b in zip(res,existing))
        complement=sum(a>0 and b==0 for a,b in zip(res,existing))
        trade=max((sum(total)/16 if k is None else total[k]/4 for k in ports),default=0)
        return (pip*sum(res)+coverage*complement+ore*(res[4]+.55*res[3])
                +road*(res[0]+res[1])+port*trade,-v)
    return tuple(sorted(range(len(profiles)),key=weight,reverse=True))


@lru_cache(maxsize=4096)
def evidence(profiles,history):
    likelihoods=[[0.0]*len(STYLES) for _ in range(4)]
    own=[None]*4
    mask=ALL
    for p,v in history:
        if not mask&(1<<v):
            return tuple(tuple(0.0 for _ in STYLES) for _ in range(4))
        for style in range(len(STYLES)):
            rank=0
            for site in rankings(profiles,own[p],style):
                if site==v:
                    break
                rank+=bool(mask&(1<<site))
            likelihoods[p][style]-=min(18,rank)/6
        mask&=~BLOCK[v]
        if own[p] is None:
            own[p]=v
    return tuple(tuple(x) for x in likelihoods)


def joint_scenarios(loglike,seat,strength):
    """Use three nearby styles per rival with weights derived from the evidence."""
    positions=[]
    for s,row in enumerate(loglike):
        maximum=max(row)
        options=sorted(range(len(STYLES)),key=lambda k:(-row[k]*strength,k))
        weights={k:exp(strength*(row[k]-maximum))+.15 for k in options[:3]}
        positions.append((options,weights))
    return tuple((tuple(options[(j+(r-seat)%3)%3] for r,(options,_) in enumerate(positions)),
                  sum(weights[options[(j+(r-seat)%3)%3]] for r,(options,weights) in enumerate(positions) if r!=seat))
                 for j in range(3))


def draft(profiles,mask,positions,sequence,styles):
    owners=list(positions)
    for s in sequence:
        v=next((v for v in rankings(profiles,owners[s],styles[s]) if mask&(1<<v)),None)
        if v is None:
            return mask
        mask&=~BLOCK[v]
        if owners[s] is None:
            owners[s]=v
    return mask


def pair_bonus(profiles,mask,first,second,config):
    combined=tuple(a+b for a,b in zip(profiles[first][0],profiles[second][0]))
    region=set(RADIUS2[first])|set(RADIUS2[second])
    open_after=mask&~BLOCK[second]
    frontier=max((sum(profiles[v][0][k]/(1+.22*combined[k]) for k in range(5))
                  for v in region if open_after&(1<<v)),default=0)
    stock=profiles[second][0]
    launch=(sum(value>0 for value in stock[:4])
            +.65*bool(stock[0] and stock[1])
            +.45*min(sum(combined[:2]),sum(combined[3:]))/7)
    return .25*config.expansion*frontier+.45*config.portfolio*launch


class AdaptiveDraftBot(SnakeCardBot):
    def __init__(self,seed,seat,base,snake,cards,config):
        super().__init__(seed,seat,base,snake,cards)
        self.adaptive=config
        self.history=[]

    def observe(self,view):
        super().observe(view)
        if len(self.history)<8:
            for e in view.events:
                if e.kind=="build" and e.data[1]=="settlement" and not any(e.data[3]) and len(self.history)<8:
                    self.history.append((e.data[0],e.data[2]))

    def choose(self,view):
        q=self.adaptive
        if view.phase!="setup_settlement" or not q.forecast:
            return super().choose(view)
        me=view.seat
        n=sum(b is not None for b in view.buildings)
        if n>=len(SETUP) or SETUP[n]!=me or not view.actions:
            return super().choose(view)
        profiles=board_features(view.board)
        owners=tuple(next((i for i,b in enumerate(view.buildings) if b and b[0]==p),None) for p in range(4))
        own=owners[me]
        mask=legal_mask(view.buildings)
        p=self.lookahead
        base={a:self.score(view,a)+.001*self.rng.random() for a in view.actions}
        if own is not None:
            return max(base,key=lambda a:base[a]+p.forecast*pair_value(profiles,own,a.args[0],p)
                       +pair_bonus(profiles,mask,own,a.args[0],q))
        rest=SETUP[n+1:]
        intermediate=rest[:rest.index(me)]
        posterior=evidence(profiles,tuple(self.history))
        scenarios=joint_scenarios(posterior,me,q.evidence)
        def predicted(a):
            v,=a.args
            updated=list(owners)
            updated[me]=v
            blocked=mask&~BLOCK[v]
            values=[]
            for styles,weight in (scenarios if intermediate else scenarios[:1]):
                allowed=draft(profiles,blocked,updated,intermediate,styles)
                best=max((pair_value(profiles,v,t,p)+pair_bonus(profiles,allowed,v,t,q)
                          for t in range(len(BLOCK)) if allowed&(1<<t)),default=0)
                values.append((best,weight))
            mean=sum(v*w for v,w in values)/sum(w for _,w in values)
            clip=(mean+q.robustness*min(v for v,_ in values))/(1+q.robustness)
            return base[a]+q.forecast*clip
        return max(sorted(base,key=base.get,reverse=True)[:14],key=predicted)


def policy(seed,seat,config):
    if config.get("architecture")!="planning-adaptive-draft-v1":
        return older_policy(seed,seat,config)
    return AdaptiveDraftBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                            read_cards(config["cards"]),read_adaptive(config["adaptive"]))
