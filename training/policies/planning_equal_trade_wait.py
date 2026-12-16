"""Evaluate equal-count off-turn trades at the next legal spending window."""
from functools import lru_cache

from planning_trade_defense import active_seat,payer_bundles
from planning_trade_recipe_retention import histograms
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,covers
from weighted_bot import position_build_objectives

ARCH="planning-equal-trade-wait-v1"
WEIGHT={"city":1.,"settlement":.92,"buy":.48}


def settings(cfg):
    if type(cfg)!=dict or set(cfg)!={"mode"} or cfg["mode"] not in ("matched","roll","seven"):
        raise ValueError("Invalid equal-trade profile")
    return cfg["mode"]


@lru_cache(maxsize=32768)
def reach(hand,goals,keep=None):
    return max((w/(1+sum(c)-min(sum(min(h,x) for h,x in zip(hand,c)),
                                 sum(hand) if keep is None else keep))**2
                for c,w in goals),default=0.)


@lru_cache(maxsize=65536)
def value(hand,goals,horizon,hist,seven):
    if not horizon:
        return reach(hand,goals)
    n=sum(hand)
    # On first seven use the best recipe that will still fit in the retained
    # hand. Freeze then, rather than guessing a new block, steal, or raid.
    stopped=reach(hand,goals,n-n//2 if seven and n>7 else None)/6
    return stopped+sum(w*value(tuple(x+y for x,y in zip(hand,inc)),goals,horizon-1,hist,seven)
                       for inc,w in hist)/36


def context(v,a,protected):
    if (protected or v.phase!="main" or v.offer is None or a.kind!="accept" or
        v.scores[v.seat]>=8 or max(v.scores)>=9 or not 4<=sum(v.hand)<=12):
        return None
    d=(v.seat-active_seat(v))%4
    reject=Action("reject")
    if not d or reject not in v.actions:
        return None
    rival,give,take=payer_bundles(v.offer,v.seat)
    if sum(give)!=sum(take) or not covers(v.hand,give):
        return None
    after=change(v.hand,give,take)
    goals=tuple((COSTS[k],WEIGHT[k]) for k,w in position_build_objectives(v.buildings,v.roads,v.seat)
                if k in WEIGHT and (k!="settlement" or w>=4) and (k!="buy" or v.development_remaining))
    points=tuple(c for c,w in goals if w>=.9)
    if not points or any(not covers(v.hand,c) and covers(after,c) for c in points):
        return None
    return reject,after,goals,d,rival,give,take


class EqualWaitBot(WinningOfferBot):
    def __init__(self,*args,offer,mode):
        super().__init__(*args,offer=offer)
        self.mode=mode
        self.trade_edits=0

    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        row=context(v,a,locked or self.last_certificate or self.last_winning_quote)
        if not row:
            return a
        reject,after,goals,d,rival,give,take=row
        now=reach(after,goals)-reach(v.hand,goals)
        if self.mode=="matched":
            delta=now
        else:
            hist,_=histograms(v.board,v.buildings,v.bank,v.robber,v.seat)
            seven=self.mode=="seven"
            delta=value(after,goals,d,hist,seven)-value(v.hand,goals,d,hist,seven)
        # Keep trades with a strong inherited own benefit; don't let a frozen
        # board approximation overrule a strong current conversion.
        if delta>=-.07 or now>.10 or self.own_value(v,rival,give,take)>1.2:
            return a
        self.trade_edits+=1
        return reject


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return EqualWaitBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),mode=settings(c["equal_trade_wait"]))
