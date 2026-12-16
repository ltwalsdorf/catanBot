"""Bounded public-state weight schedules for ordinary permanent purchases."""
from dataclasses import replace
from math import exp, isfinite
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH="planning-state-weights-v1"
CONTEXTS=("intercept","race","development_supply","construction_mix")
HEADS=(
    {"road_value":1.,"road_reserve":-.65,"road_award":.48},
    {"buy_value":1.,"army":.65},
    {"production":1.,"diversity":.55,"city_resources":.60}
)
LIMIT=.72
ACTIONS=frozenset(("road","buy","city","settlement"))

def clamp(x,lo=-1.,hi=1.):
    return max(lo,min(hi,x))

def context(v):
    """Public score pressure and the acting seat's resource production profile."""
    seat=v.seat
    # Unblocked rates describe persistent board structure, not a transitory robber.
    wood,brick,sheep,wheat,ore=production(v.board,v.buildings,None)[seat]
    peak=max(v.scores)
    race=clamp((peak-6)/3)
    build=min(wood,brick,sheep,wheat)
    dev=min(sheep,wheat,ore)
    development_supply=clamp((dev-build)*4)
    construction_mix=clamp((min(wheat,ore)-min(wood,brick))*4)
    return 1.,race,development_supply,construction_mix

def coefficients(raw):
    if (not isinstance(raw,list) or len(raw)!=len(HEADS) or
        any(not isinstance(row,list) or len(row)!=len(CONTEXTS) or
            any(type(x) not in (int,float) or not isfinite(x) or abs(x)>LIMIT for x in row)
            for row in raw)):
        raise ValueError("Invalid state-varying planning coefficients")
    return tuple(map(tuple,raw))

class StateWeightsBot(WinningOfferBot):
    def __init__(self,*args,offer,schedule):
        super().__init__(*args,offer=offer)
        self.schedule=schedule
        self._weight_context=None
        self._scheduled=None
        self._schedule_depth=False
        self.enabled=any(any(row) for row in schedule)
        self.scheduled_scores=0

    def choose(self,v):
        self._weight_context=None
        self._scheduled=None
        try:
            return super().choose(v)
        finally:
            self._weight_context=None
            self._scheduled=None

    def score(self,v,action,road_lengths=None):
        if (not self.enabled or self._schedule_depth or action.kind not in ACTIONS or
            v.phase!="main" or v.offer is not None or v.scores[v.seat]>=9):
            return super().score(v,action,road_lengths)
        if self._weight_context is not v:
            signals=context(v)
            logits=(clamp(sum(c*s for c,s in zip(row,signals)),-LIMIT,LIMIT)
                    for row in self.schedule)
            root=self.policy
            patch={name:min(8.,getattr(root,name)*exp(scale*strength))
                   for head,scale in zip(HEADS,logits) for name,strength in head.items()}
            p=replace(root,**patch)
            w=replace(self.weights,expansion=p.road_value,development=p.buy_value,
                army_race=p.army,road_race=p.road_award,production=p.production,
                diversity=p.diversity,city_resources=p.city_resources)
            self._weight_context=v
            self._scheduled=(p,w)
        original=self.policy,self.weights
        self.policy,self.weights=self._scheduled
        self._schedule_depth=True
        self.scheduled_scores+=1
        try:
            return super().score(v,action,road_lengths)
        finally:
            self.policy,self.weights=original
            self._schedule_depth=False

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    schedule=coefficients(cfg["state_weights"])
    return StateWeightsBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),schedule=schedule)
