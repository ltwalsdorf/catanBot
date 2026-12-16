"""Reprice a premium counter using only the cards the other player already offered."""
from itertools import combinations_with_replacement
from math import isfinite

from planning_counteroffer import possible_builds
from planning_winning_offer import (WinningOfferBot, parameters, policy as previous,
    read_cards, read_commit, read_counter, read_defense, read_monopoly, read_offer,
    read_premium, read_snake)
from resource_tracker import change
from simulator import Action,COSTS,bundle,covers
from weighted_bot import build_deficit, position_build_objectives

ARCH="planning-revealed-counter-v1"
BUNDLES={n:tuple(bundle(r) for r in combinations_with_replacement(range(5),n)) for n in (2,3)}


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"condition","weight"}:
        raise ValueError("Invalid revealed-counter checkpoint")
    c,w=raw["condition"],raw["weight"]
    if type(c) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=3:
        raise ValueError("Invalid revealed-counter values")
    return c,w


def posterior(beliefs,revealed,condition):
    """Drop holdings inconsistent with the funded originating offer, not counter terms."""
    normal=sum(beliefs.values())
    if not normal:return ()
    fit=tuple((h,w) for h,w in beliefs.items() if covers(h,revealed))
    mass=sum(w for _,w in fit)
    # A particle dropout is not evidence of a different hand. Use the explicit
    # fallback in both stages when sufficient conditioned support is absent.
    keep=fit if condition and mass>=.08*normal else tuple(beliefs.items())
    denom=sum(w for _,w in keep)
    return tuple((h,w/denom) for h,w in keep)


def term_estimate(samples,give,take,objectives,price):
    closure=pay=0.
    for h,weight in samples:
        if not covers(h,take):continue
        pay+=weight
        after=change(h,take,give)
        benefit=max((w*((1+build_deficit(after,COSTS[k]))**-2
                         -(1+build_deficit(h,COSTS[k]))**-2) for k,w in objectives),default=0.)
        closure+=weight*max(.04,min(.94,.20+.17*benefit-.052*price))
    return pay,closure


class RevealedCounterBot(WinningOfferBot):
    def __init__(self,*args,offer,revealed_counter):
        super().__init__(*args,offer=offer)
        self.revealed_counter=revealed_counter
        self.counter_info=None

    def choose(self,v):
        self.counter_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        conditioned,w=self.revealed_counter
        orig=v.offer
        if (not w or lock or self.last_certificate or self.last_winning_quote or v.phase!="main"
                or not orig or v.scores[v.seat]>=8 or v.scores[orig.maker]>=8
                or a.kind!="counter" or Action("counter") not in v.actions):
            return a
        target,give,take=a.args
        n=sum(take)
        if target!=orig.maker or sum(give)!=1 or n not in BUNDLES or not covers(v.hand,give):
            return a
        samples=posterior(self.beliefs(target),orig.give,conditioned)
        if not samples:return a
        opts=tuple((k,q) for k,q in position_build_objectives(v.buildings,v.roads,target)
                   if k!="buy" or v.development_remaining)
        mine=tuple(COSTS[k] for k in possible_builds(v,v.seat))
        ready=lambda g:tuple(covers(change(v.hand,give,g),c) for c in mine)
        fixed=ready(take)
        baseline=self.own_value(v,target,give,take)
        pay0,close0=term_estimate(samples,give,take,opts,n-1)
        best=(.018,a)
        for alt in BUNDLES[n]:
            if (alt==take or any(x and y for x,y in zip(alt,give)) or
                    not any(x and y for x,y in zip(alt,orig.give)) or
                    any(x and not y for x,y in zip(fixed,ready(alt)))):
                continue
            gain=self.own_value(v,target,give,alt)
            if gain<max(.08,baseline-.38):continue
            pay,close=term_estimate(samples,give,alt,opts,n-1)
            if pay<.22 or pay+.03<pay0:continue
            d=(gain-baseline)+w*(close-close0)
            if d>best[0]:
                best=(d,Action("counter",(target,give,alt)))
        self.counter_info=(a,best[1])
        return best[1]


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:
        return previous(seed,seat,model)
    return RevealedCounterBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        revealed_counter=settings(model["revealed_counter"]))
