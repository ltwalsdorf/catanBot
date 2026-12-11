"""Price spare cards according to the other player's visible needs."""
from dataclasses import dataclass, fields
from itertools import combinations_with_replacement
from math import isfinite
from planning_cards import read_cards
from planning_counteroffer import read_counter, possible_builds, change_in_finish
from planning_monopoly import MonopolyBot, policy as older, read_monopoly
from planning_snake import read_snake
from planning_v2 import parameters, production
from resource_tracker import change
from simulator import Action, COSTS, bank_rate, bundle, covers
from weighted_bot import build_deficit, position_build_objectives


@dataclass(frozen=True)
class TradePremium:
    minimum: float
    premium: float
    opening: float
    scarcity: float
    protection: float


def read_premium(config):
    if not isinstance(config,dict) or set(config)!={f.name for f in fields(TradePremium)}:
        raise ValueError("Invalid premium trade fields")
    if any(type(v) not in (float,int) or not isfinite(v) or not 0<=v<=5 for v in config.values()):
        raise ValueError("Invalid premium trade coefficient")
    return TradePremium(**config)


class PremiumBot(MonopolyBot):
    def __init__(self, seed, seat, base, snake, cards, trade, mono, premium):
        super().__init__(seed,seat,base,snake,cards,trade,mono)
        self.premium=premium

    def premium_options(self, view, rival, outgoing, hint, proactive=False):
        if not view.hand[outgoing] or view.hand_sizes[rival]<2:
            return
        give=bundle([outgoing])
        weights=self.premium
        beliefs=self.beliefs(rival)
        if not beliefs:
            return
        # An actual offer proves those payment cards exist, not that additional
        # cards exist. Condition on the visible bundle when consistent.
        eligible=[(h,p) for h,p in beliefs.items() if not hint or covers(h,hint)]
        if not eligible:
            eligible=list(beliefs.items())
        cards=sorted(eligible,key=lambda z:z[1],reverse=True)[:16]
        mass=sum(p for _,p in cards)
        if not mass:
            return
        rates=production(view.board,view.buildings,view.robber)[rival]
        goals=tuple((k,w) for k,w in position_build_objectives(view.buildings,view.roads,rival)
                    if k!="buy" or view.development_remaining)
        rivals_vp=view.scores[rival]
        best_builds=possible_builds(view,rival)
        ports=tuple(bank_rate(view.board.ports,view.buildings,rival,r) for r in range(5))
        def progress(hand):
            return max((w/(1+build_deficit(hand,COSTS[k]))**2 for k,w in goals),default=0)
        previews=[(h,p/mass,progress(h)) for h,p in cards]
        known_resources=[r for r in range(5) if r!=outgoing and any(h[r] for h,_,_ in previews)]
        for count in (2,3):
            if count>view.hand_sizes[rival] or count>ports[outgoing]:
                continue
            for resources in combinations_with_replacement(known_resources,count):
                if hint and not any(hint[r] for r in resources):
                    continue
                take=bundle(resources)
                benefit=self.own_value(view,rival,give,take)
                if benefit<=0:
                    continue
                chance=risk=0.
                for hand,prob,before in previews:
                    if not covers(hand,take):
                        continue
                    after=change(hand,take,give)
                    improvement=progress(after)-before
                    shortage=max(0.,.25-rates[outgoing])
                    if improvement+.22*weights.scarcity*shortage>.022*(count-1):
                        chance+=prob*min(.88,.28+improvement*.68)
                    if rivals_vp>=7 and change_in_finish(hand,after,best_builds):
                        risk+=prob*(1.6 if rivals_vp>=9 else .7 if rivals_vp==8 else .22)
                if chance<weights.minimum*.12:
                    continue
                value=chance*(benefit+weights.premium*.16*(count-1))-self.deal.risk*weights.protection*risk
                if value>.075:
                    yield value,take

    def choose(self,view):
        a=super().choose(view)
        if a.kind not in ("reject","counter") or self.counter_seen or not view.offer or not self.premium.premium:
            return a
        o=view.offer
        options=[]
        for out,n in enumerate(o.take):
            if n:
                for value,take in self.premium_options(view,o.maker,out,o.give):
                    options.append((value,out,take))
        if not options:
            return a
        value,out,take=max(options)
        if a.kind=="counter":
            _,g,t=a.args
            fallback=self.own_value(view,o.maker,g,t)
            if value<.24*max(0,fallback):
                return a
        return Action("counter",(o.maker,bundle([out]),take))

    def offers(self,view):
        offers=sorted(super().offers(view),key=lambda x:x[0],reverse=True)
        if not self.premium.opening or not offers:
            yield from offers
            return
        for j,(value,a) in enumerate(offers):
            rival,give,take=a.args
            if j<2 and sum(give)==sum(take)==1:
                out=give.index(1)
                premium=max(self.premium_options(view,rival,out,None,True),default=None)
                if premium and premium[0]*self.premium.opening>value:
                    yield premium[0]*self.premium.opening,Action("offer",(rival,give,premium[1]))
                    continue
            yield value,a


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-premium-v1":
        return older(seed,seat,config)
    return PremiumBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                      read_cards(config["cards"]),read_counter(config["counteroffer"]),
                      read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]))
