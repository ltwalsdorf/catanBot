"""Contextual road-versus-army pressure, preserving the incumbent's finish search."""
from math import isfinite
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS, DECK, SEATS, longest_road

ARCH="planning-award-runway-v1"

def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"context","weight"} or type(raw["context"]) is not bool:
        raise ValueError("Invalid runway config")
    w=raw["weight"]
    if type(w) not in (float,int) or not isfinite(w) or not 0<=w<=3:
        raise ValueError("Invalid runway strength")
    return raw["context"],w

def target(values,holder,seat,minimum):
    return max(minimum,max(values[i] for i in SEATS if i!=seat)+int(holder!=seat))

def funded(hand,cost):
    return min(hand[r]/a for r,a in enumerate(cost) if a)

def readiness(gap,pace,credit,capacity):
    """Bounded relative opportunity, not a calibrated probability."""
    if gap>capacity:return 0.
    return 1/(1+max(0.,gap-credit)/max(.14,pace))

def runways(v,lengths):
    i=v.seat
    rates=production(v.board,v.buildings,v.robber)[i]
    road_pace=funded(rates,COSTS["road"])
    dev_pace=funded(rates,COSTS["buy"])
    rg=max(1,target(lengths,v.road_award,i,5)-lengths[i])
    ag=max(0,target(v.knights_played,v.army_award,i,3)-v.knights_played[i])
    own_knights=sum(k=="knight" for k,_ in v.development)
    pending=own_knights
    remaining_knights=max(0,DECK.count("knight")-sum(v.knights_played)-own_knights)
    unknown=v.development_remaining+sum(v.development_sizes[j] for j in SEATS if j!=i)
    draw=remaining_knights/max(1,unknown) if v.development_remaining else 0.
    road=readiness(rg,.30+.75*road_pace,min(2.,funded(v.hand,COSTS["road"])),
                   15-v.roads.count(i)) if v.road_award!=i else 0.
    # Already-held knights reduce the need to buy, but cannot be played all at once.
    army=readiness(max(1,ag-pending),.15+draw*(.18+dev_pace),
                   min(1.5,funded(v.hand,COSTS["buy"]))*draw,
                   min(v.development_remaining,remaining_knights)) if v.army_award!=i else 0.
    if ag<=pending:army=0.
    return road,army

class AwardRunwayBot(WinningOfferBot):
    def __init__(self,*args,offer,runway):
        super().__init__(*args,offer=offer)
        self.runway=runway
        self._last=None
        self.bias=(0.,0.)
        self.evaluations=0

    def choose(self,v):
        self._last=None
        try:
            return super().choose(v)
        finally:
            self._last=None

    def score(self,v,a,road_lengths=None):
        base=super().score(v,a,road_lengths)
        i=v.seat
        if (base>=100 or a.kind not in ("road","buy") or v.phase!="main" or
                v.offer is not None or not 4<=v.scores[i]<=8):
            return base
        contextual,w=self.runway
        if w==0:return base
        if self._last is not v:
            if contextual:
                ls=road_lengths if road_lengths is not None else tuple(longest_road(v.buildings,v.roads,j) for j in SEATS)
                rd,ar=runways(v,ls)
                signal=max(-1.,min(1.,2*(rd-ar)))
            else:
                # Matched score-only pivot: favor cards while scores are low, roads while high.
                signal=(v.scores[i]-6)/2
            self._last=v
            race=.68+.12*max(0,max(v.scores)-6)
            road_extra=w*race*signal if v.road_award!=i else 0.
            army_extra=-w*race*signal if v.army_award!=i and v.development_remaining else 0.
            self.bias=(road_extra,army_extra)
        self.evaluations+=1
        return base+self.bias[a.kind=="buy"]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return AwardRunwayBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),runway=settings(cfg["award_runway"]))
