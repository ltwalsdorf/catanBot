"""Quantify immediate rival projects interrupted by playing Monopoly."""
from math import fsum,isfinite
from planning_monopoly import options,take_count
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,covers

ARCH="planning-monopoly-denial-v1"

def settings(c):
    if not isinstance(c,dict) or set(c)!={"posterior","weight"} or type(c["posterior"]) is not bool:
        raise ValueError("Invalid Monopoly denial config")
    w=c["weight"]
    if type(w) not in (float,int) or not isfinite(w) or not 0<=w<=7:
        raise ValueError("Invalid denial strength")
    return c["posterior"],w

def lost_project(hand,goals,resource):
    """Difference in the best immediate fully funded project, not a card-count tax."""
    before=max((w for c,w in goals if covers(hand,c)),default=0.)
    after=hand[:resource]+(0,)+hand[resource+1:]
    remain=max((w for c,w in goals if covers(after,c)),default=0.)
    return before-remain

def interruption(hands,goals,r,posterior):
    if not hands or not goals:return 0.
    mass=fsum(hands.values())
    if not mass:return 0.
    if posterior:return fsum(w*lost_project(h,goals,r) for h,w in hands.items())/mass
    mean=tuple(fsum(w*h[i] for h,w in hands.items())/mass for i in range(5))
    return lost_project(mean,goals,r)

class MonopolyDenialBot(WinningOfferBot):
    def __init__(self,*args,offer,monopoly_denial):
        super().__init__(*args,offer=offer)
        self.monopoly_denial=monopoly_denial
        self._denial_view=None
        self._denial={}
        self.evaluations=0
        self.edits=0
    def choose(self,v):
        self._denial_view=None
        self._denial={}
        try:
            return super().choose(v)
        finally:
            self._denial_view=None
            self._denial={}
    def score(self,v,a,road_lengths=None):
        base=super().score(v,a,road_lengths)
        posterior,w=self.monopoly_denial
        seat=v.seat
        if (base>=100 or not w or a.kind!="monopoly" or v.phase!="main" or v.offer is not None or
                v.scores[seat]>=9 or a not in v.actions):
            return base
        r=a.args[0]
        if not take_count(v,r):return base
        if self._denial_view is not v:
            self._denial_view=v
            self._denial={}
        if r not in self._denial:
            q=0.
            for rival in range(4):
                if rival==seat or v.scores[rival]<5 or not v.hand_sizes[rival]:continue
                goals=tuple((COSTS[k],1. if k in ("city","settlement") else .38) for k,_ in options(v,rival))
                pressure=.45+.18*(min(9,v.scores[rival])-5)
                tempo=(1.,.80,.63)[(rival-seat)%4-1]
                q+=pressure*tempo*interruption(self.beliefs(rival),goals,r,posterior)
            self.evaluations+=1
            self.edits+=q>1e-10
            self._denial[r]=min(1.5,q)
        return base+w*self._denial[r]

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return MonopolyDenialBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),monopoly_denial=settings(c["monopoly_denial"]))
