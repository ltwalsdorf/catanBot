"""Compare legal ordinary actions by build options that survive a card loss."""
from functools import lru_cache
from math import isfinite
from planning_build_pair import roll_outcomes
from planning_certified_finish import initial,score
from planning_successor_value import KINDS,eligible,road_length,successor
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS
from weighted_bot import position_build_objectives

ARCH="planning-option-survival-v1"

@lru_cache(maxsize=65536)
def option_value(hand,menu):
    # First and second distinct recipes represent alternatives, not two
    # builds one could necessarily pay for with the same hand.
    scores=sorted((w/(1+sum(max(0,x-y) for x,y in zip(COSTS[k],hand)))**1.35
                   for k,w in menu),reverse=True)
    return (scores[0]+(.24*scores[1] if len(scores)>1 else 0.)) if scores else 0.

@lru_cache(maxsize=32768)
def shock(hand,menu):
    intact=option_value(hand,menu)
    n=sum(hand)
    if not n:return intact,intact
    steal=0.;wipe=intact
    for i,c in enumerate(hand):
        if c:
            one=hand[:i]+(c-1,)+hand[i+1:]
            none=hand[:i]+(0,)+hand[i+1:]
            steal+=c*option_value(one,menu)/n
            wipe=min(wipe,option_value(none,menu))
    return steal,wipe

def components(v,root,a):
    q=successor(root,v,a)
    if q is None:return None
    seat=v.seat
    menu=tuple((k,w) for k,w in position_build_objectives(q.buildings,q.roads,seat)
               if k!="buy" or v.development_remaining>int(a.kind=="buy"))
    intact=steal=scarce=0.
    for m,h,_ in (*roll_outcomes(v.board,q.buildings,v.robber,seat,q.bank),(6,(0,)*5,None)):
        t=tuple(c+d for c,d in zip(q.hand,h))
        x,y=shock(t,menu)
        intact+=m*option_value(t,menu)/36.
        steal+=m*x/36.
        scarce+=m*y/36.
    return intact,steal,scarce,score(q,seat)

def signal(a,mode):
    intact,steal,wipe,_=a
    if mode=="plain":return intact
    # These are stress scenario mixtures, not predictions that a monopoly
    # occurs on a particular roll. Their effect is tested in full games.
    if mode=="steal":return .40*intact+.60*steal
    return .40*intact+.35*steal+.25*wipe

def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weight"}:raise ValueError("Invalid option survival")
    m,w=c["mode"],c["weight"]
    if m not in ("plain","steal","mixed") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=3:
        raise ValueError("Invalid option survival values")
    return m,w

class SurvivalBot(WinningOfferBot):
    def __init__(self,*args,offer,survival):
        super().__init__(*args,offer=offer)
        self.survival=survival
        self.survival_info=None
        self.changed_turn=None
    def choose(self,v):
        self.survival_info=None
        queued=bool(self.cert_queue)
        a=super().choose(v)
        mode,w=self.survival
        if not w or self.changed_turn==v.turn or not eligible(self,v,a,queued):return a
        lengths=tuple(road_length(v.buildings,v.roads,p) for p in range(4)) if any(x.kind=="road" for x in v.actions) else None
        prior=self.score(v,a,lengths)
        if prior>=100:return a
        options=sorted(((self.score(v,b,lengths),b) for b in v.actions if b.kind in KINDS and b!=a),
                       key=lambda z:(-z[0],z[1].kind,z[1].args))[:4]
        options=[(s,b) for s,b in options if prior-3.<=s<100]
        if not options:return a
        root=initial(v)
        x=components(v,root,a)
        if x is None:return a
        best=(prior,a,x)
        for s,b in options:
            y=components(v,root,b)
            if y is None or y[-1]<x[-1]:continue
            rank=s+w*(signal(y,mode)-signal(x,mode))
            if rank>best[0]+.04:best=(rank,b,y)
        new=best[1]
        self.survival_info=(a,new,x,best[2])
        if new!=a:self.changed_turn=v.turn
        return new

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return SurvivalBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),survival=configure(c["option_survival"]))
