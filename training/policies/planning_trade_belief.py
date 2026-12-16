"""Condition public hand beliefs on legal trade signals and learned discard choices."""
from collections import defaultdict
from functools import lru_cache
from math import exp,fsum,isfinite

from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from resource_tracker import (ResourceTracker,RESOURCE_EVENTS,DETAIL_EVENTS,RESOURCE_TYPES,
                              change,discard_choices,event_updates,replace)
from simulator import COSTS,covers

NAMES=("wood","brick","wool","grain","ore","variety","road_ready","settlement_ready",
       "city_ready","buy_ready","settlement_progress","city_progress","buy_progress","duplicates")
COST_KINDS=("road","settlement","city","buy")


def retained_features(before,discard):
    h=change(before,discard)
    deficits=[sum(max(0,c-n) for n,c in zip(h,COSTS[k])) for k in COST_KINDS]
    return (tuple(min(n,5)/5 for n in h)+(sum(n>0 for n in h)/5,)+
            tuple(float(d==0) for d in deficits)+
            tuple(1./(1+d) for d in deficits[1:])+
            (sum(max(0,n-2) for n in h)/max(1,sum(h)),))


@lru_cache(maxsize=2048)
def discard_probabilities(hand,size,w,strength):
    options=discard_choices(hand,size)
    if len(options)<=1:return tuple((d,1.) for d in options)
    logits=[strength*sum(f*v for f,v in zip(retained_features(hand,d),w)) for d in options]
    high=max(logits)
    p=[exp(x-high) for x in logits];total=fsum(p)
    return tuple((d,.08/len(options)+.92*z/total) for d,z in zip(options,p))


class TradeBeliefTracker(ResourceTracker):
    def __init__(self,seat,evidence,weights,strength):
        super().__init__(seat)
        self.evidence,self.discard_weights,self.discard_strength=evidence,weights,strength
        self.pending=None

    def update(self,observation):
        if observation.seat!=self.seat:
            raise ValueError("Observation belongs to a different seat")
        weights=self._weights
        events=observation.events
        for index,event in enumerate(events):
            kind,data=event.kind,event.data
            if kind in ("offer","counter"):
                quote,=data
                self.pending=quote
                if self.evidence:
                    weights={h:p for h,p in weights.items() if covers(h[quote.maker],quote.give)}
                continue
            if kind=="accept":
                responder,=data
                if self.evidence and self.pending is not None and responder!=self.pending.maker:
                    # A broadcast reject can change target without a new offer event.
                    weights={h:p for h,p in weights.items() if covers(h[responder],self.pending.take)}
                continue
            if kind in ("trade","turn","cancel","win"):
                self.pending=None
            # Rejection does not prove either affordability or insolvency.
            if kind not in RESOURCE_EVENTS:
                continue
            detail=None
            if kind in DETAIL_EVENTS and index+1<len(events) and events[index+1].kind==DETAIL_EVENTS[kind]:
                detail=events[index+1]
            out=defaultdict(float)
            for hands,weight in weights.items():
                if kind=="discard" and detail is None and self.discard_strength:
                    seat,size=data
                    updates=((replace(hands,seat,change(hands[seat],d)),p)
                             for d,p in discard_probabilities(hands[seat],size,self.discard_weights,self.discard_strength))
                else:
                    updates=event_updates(hands,event,detail)
                for new,like in updates:
                    out[new]+=weight*like
            weights=out
        consistent={h:p for h,p in weights.items()
                    if h[self.seat]==observation.hand and tuple(map(sum,h))==observation.hand_sizes
                    and all(sum(k[r] for k in h)==19-observation.bank[r] for r in RESOURCE_TYPES)}
        total=fsum(consistent.values())
        if not total:
            raise ValueError("No resource hands fit the trade-evidence observation")
        self._weights={h:p/total for h,p in consistent.items()}


def read_config(raw):
    if not isinstance(raw,dict) or set(raw)!={"evidence","discard_weights","discard_strength"}:
        raise ValueError("Invalid trade-belief configuration")
    e,w,s=raw["evidence"],raw["discard_weights"],raw["discard_strength"]
    if type(e) is not bool or not isinstance(w,list) or len(w)!=len(NAMES) or any(type(z) not in (int,float) or not isfinite(z) or abs(z)>20 for z in w):
        raise ValueError("Invalid trade-belief evidence or weights")
    if type(s) not in (int,float) or not isfinite(s) or not 0<=s<=2:
        raise ValueError("Invalid discard strength")
    return e,tuple(w),s


class TradeBeliefBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,belief):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.tracker=TradeBeliefTracker(seat,*belief)


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-belief-v1":
        return older(seed,seat,config)
    return TradeBeliefBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_counter(config["counteroffer"]),
                         read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                         read_defense(config["trade_defense"]),read_config(config["trade_belief"]))
