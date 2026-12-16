"""Choose a return settlement by the value of switching the first funded project."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite
from planning_opening_cashflow import exact_launch,production_signature
from planning_opening_sequence import exits
from planning_snake import board_features,pair_value
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake, read_cards,
    read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS,covers

ARCH="planning-opening-flex-v1"
CAP=(2,2,1,2,3)
GOALS=((2,2,1,1,0),COSTS["city"],COSTS["buy"],COSTS["road"])

def settings(v):
    if type(v) is not dict or set(v)!={"flexible","weight"} or type(v["flexible"]) is not bool:
        raise ValueError("Invalid opening-flex model")
    w=v["weight"]
    if type(w) not in (float,int) or not isfinite(w) or not 0<=w<=12:
        raise ValueError("Invalid opening-flex strength")
    return v["flexible"],w

@lru_cache(maxsize=12288)
def outcomes(launch,distribution,rolls):
    """Unspent hand distributions, same natural 2d6 roll for all resources."""
    m={tuple(min(x,c) for x,c in zip(launch,CAP)):1.}
    for _ in range(rolls):
        nm=defaultdict(float)
        for h,w in m.items():
            for d,n in distribution:
                hh=tuple(min(c,a+b) for a,b,c in zip(h,d,CAP))
                nm[hh]+=w*n/36.
        m=nm
    return tuple(m.items())

def objective(out,weights):
    single=[0.]*len(GOALS)
    switch=0.
    for h,p in out:
        available=[w*int(covers(h,c)) for c,w in zip(GOALS,weights)]
        switch+=p*max(available)
        for i,x in enumerate(available):single[i]+=p*x
    return switch,max(single)

def estimate(v,first,second,p,flex):
    area=exits(v,first,second)
    pip=max((sum(p[i][0]) for i in area),default=0)
    # Paid road is a lower-value standalone action. A complete two-spend
    # recipe can count as expansion only if a plausible third site exists.
    weights=((.84+.022*min(12,pip)) if area else 0.,1.,.43,.16+.014*min(12,pip))
    hand=exact_launch(v.board,second)
    gains=production_signature(v.board,first,second)
    return sum(w*objective(outcomes(hand,gains,rolls),weights)[not flex]
               for rolls,w in ((4,.45),(8,.55)))

class OpeningFlexBot(WinningOfferBot):
    def __init__(self,*args,offer,opening_flex):
        super().__init__(*args,offer=offer)
        self.opening_flex=opening_flex
        self.evaluations=0
        self.edits=0

    def choose(self,v):
        a=super().choose(v)
        flex,w=self.opening_flex
        if not w or v.phase!="setup_settlement" or a.kind!="settlement":return a
        own=[i for i,b in enumerate(v.buildings) if b and b[0]==v.seat]
        if len(own)!=1:return a
        first=own[0]
        p=board_features(v.board)
        def score(t):
            return self.score(v,t)+self.lookahead.forecast*pair_value(p,first,t.args[0],self.lookahead)
        base=score(a)
        shortlist=sorted(((score(t),t) for t in v.actions if t.kind=="settlement" and t!=a),
                         key=lambda z:(-z[0],z[1].args))[:7]
        viable=[(s,t) for s,t in shortlist if s>=base-2.7]
        if not viable:return a
        self.evaluations+=1
        root=estimate(v,first,a.args[0],p,flex)
        entries=[(s-base+w*(estimate(v,first,t.args[0],p,flex)-root),t) for s,t in viable]
        gain,b=max(entries,key=lambda z:(z[0],tuple(-i for i in z[1].args)))
        if gain>.035:
            self.edits+=1
            return b
        return a

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return OpeningFlexBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),opening_flex=settings(c["opening_flex"]))
