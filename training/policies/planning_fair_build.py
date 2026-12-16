"""Accept an even off-turn trade for build access only when the active rival is safe."""
from functools import lru_cache
from math import isfinite

from board import INCIDENT, POINTS, settlement_site_open
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action, COSTS, covers

ARCH="planning-fair-build-v1"
ACCEPT=Action("accept")
CAPS=(.05,.25,.5)


@lru_cache(maxsize=8192)
def position(buildings,roads,seat):
    city=buildings.count((seat,2))<4 and (seat,1) in buildings
    settlement=buildings.count((seat,1))<5 and any(
        settlement_site_open(buildings,j) and any(roads[e]==seat for e in INCIDENT[j])
        for j in range(len(POINTS)))
    return tuple(k for k,usable in (("city",city),("settlement",settlement)) if usable)


def funds(hand,kinds):
    return frozenset(k for k in kinds if covers(hand,COSTS[k]))


def context(view,chosen,pending=False):
    offer=view.offer
    if (pending or view.phase!="main" or chosen.kind not in ("reject","counter")
            or offer is None or offer.target!=view.seat or offer.maker!=active_seat(view)
            or offer.maker==view.seat or ACCEPT not in view.actions
            or sum(offer.give)!=1 or sum(offer.take)!=1
            or view.scores[offer.maker]>=8 or max(view.scores)>=9):
        return None
    kinds=position(view.buildings,view.roads,view.seat)
    before=funds(view.hand,kinds)
    after=funds(change(view.hand,offer.take,offer.give),kinds)
    # Do not swap away a funded recipe for a different one. Only count a
    # strict increase in the actually placeable city/settlement portfolio.
    if not before<after:return None
    return tuple(sorted(after-before))


def risk(bot,v):
    o=v.offer
    kinds=position(v.buildings,v.roads,o.maker)
    total=grant=0.
    for hand,w in bot.beliefs(o.maker).items():
        if w<=0 or not covers(hand,o.give):continue
        total+=w
        before=funds(hand,kinds)
        after=funds(change(hand,o.give,o.take),kinds)
        grant+=w*bool(after-before)
    # Unknown posterior is not evidence that the active player is safe.
    return grant/total if total>=1e-6 else None


class FairBuildBot(WinningOfferBot):
    def __init__(self,*args,offer,cap):
        super().__init__(*args,offer=offer)
        self.cap=cap
        self.fair_build_info=None

    def choose(self,v):
        pending=bool(self.cert_queue)
        a=super().choose(v)
        self.fair_build_info=None
        k=context(v,a,pending or self.last_certificate or self.last_winning_quote)
        if not k:return a
        r=risk(self,v)
        b=ACCEPT if self.cap==1 or r is not None and r<=self.cap else a
        self.fair_build_info=(a,b,k,r)
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    cap=c["fair_build_cap"]
    if type(cap) not in (int,float) or not isfinite(cap) or not 0<=cap<=1:
        raise ValueError("Invalid fair trade risk cap")
    return FairBuildBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),cap=cap)
