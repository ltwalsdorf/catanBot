"""Rank premium quotes against affordable maritime replacements, not just port rates."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import exp,isfinite

from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer,BUNDLES)
from planning_trade_defense import active_seat
from planning_counteroffer import possible_builds,change_in_finish
from planning_v2 import production
from resource_tracker import change
from simulator import COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-bank-quote-v1"
@dataclass(frozen=True)
class Quote:
    rival_bank:float
    own_bank:float
    delay:float
    wider:float
    pressure:float

LIMITS=((0.,1.8),(0.,1.5),(0.,1.),(0.,1.),(.6,2.5))

def configure(raw):
    names=tuple(f.name for f in fields(Quote))
    if not isinstance(raw,dict) or set(raw)!=set(names):raise ValueError("Invalid bank quote keys")
    if any(type(raw[k]) not in (int,float) or not isfinite(raw[k]) or not lo<=raw[k]<=hi
           for k,(lo,hi) in zip(names,LIMITS)):
        raise ValueError("Invalid bank quote setting")
    return Quote(**raw)

@lru_cache(maxsize=16384)
def position_value(hand,goals):
    """Keep spare cards valuable, but value immediately funded builds more."""
    return .045*sum(hand)+max((weight/(1+build_deficit(hand,COSTS[k]))**2
                for k,weight in goals),default=0.)

def ports(v,seat):
    return tuple(bank_rate(v.board.ports,v.buildings,seat,r) for r in range(5))

def goals(v,seat):
    return tuple((k,w) for k,w in position_build_objectives(v.buildings,v.roads,seat)
                 if k!="buy" or v.development_remaining)

@lru_cache(maxsize=32768)
def best_bank(hand,limits,supply,objectives,wanted):
    """One exact affordable payment type; wanted=None compares every supplied card."""
    best=position_value(hand,objectives)
    for payment,n in enumerate(limits):
        if hand[payment]<n:continue
        outgoing=bundle([payment]*n)
        for incoming in (range(5) if wanted is None else (wanted,)):
            if incoming==payment or not supply[incoming]:continue
            h=change(hand,outgoing,bundle([incoming]))
            best=max(best,position_value(h,objectives))
    return best

class BankQuoteBot(WinningOfferBot):
    def __init__(self,*args,offer,quote):
        super().__init__(*args,offer=offer)
        self.bank_quote=quote
        self.quote_scored=0
        self.quote_dominated_mass=0.
        self.quote_expanded=0

    def premium_options(self,v,rival,outgoing,hint,proactive=False):
        if not v.hand[outgoing] or v.hand_sizes[rival]<2:return
        q=self.bank_quote
        p=self.premium
        owner=v.seat
        give=bundle([outgoing])
        my_goals=goals(v,owner)
        own_now=position_value(v.hand,my_goals)
        supply=tuple(n>0 for n in v.bank)
        bank_me=(best_bank(v.hand,ports(v,owner),supply,my_goals,None)-own_now
                 if q.own_bank and active_seat(v)==owner else 0.)
        his=goals(v,rival)
        prt=ports(v,rival)
        scores=v.scores
        buys=possible_builds(v,rival)
        beliefs=self.beliefs(rival)
        samples=[(h,w) for h,w in beliefs.items() if not hint or covers(h,hint)]
        if not samples:
            samples=list(beliefs.items())  # Sparse posterior is not proof of impossibility.
        m=sum(w for _,w in samples)
        if not m:return
        top=sorted(samples,key=lambda z:-z[1])[:16]
        enemy_now=active_seat(v)==rival
        wait=1. if enemy_now else q.delay
        rates=production(v.board,v.buildings,v.robber)[rival]
        rivals=tuple((h,w/m,position_value(h,his),
                     best_bank(h,prt,supply,his,outgoing) if q.rival_bank else position_value(h,his))
                     for h,w in top)
        for count in (2,3):
            if count>v.hand_sizes[rival] or (not q.wider and count>prt[outgoing]):continue
            for take in BUNDLES[count]:
                if take[outgoing] or (hint and not any(n and h for n,h in zip(take,hint))):continue
                own=self.own_value(v,rival,give,take)
                if own<=0:continue
                h1=change(v.hand,give,take)
                net_me=position_value(h1,my_goals)-own_now
                grace=max(0.,bank_me-max(0.,net_me))
                chance=risk=dominated=0.
                for h,w,before,alternative in rivals:
                    if not covers(h,take):continue
                    h2=change(h,take,give)
                    after=position_value(h2,his)
                    improve=after-before+.045*(count-1)
                    need=improve+.22*p.scarcity*max(0.,.25-rates[outgoing])
                    if need<=.022*(count-1):continue
                    # Price drops smoothly if a feasible bank conversion beats this exact quote.
                    gap=max(0.,alternative-max(before,after))
                    dominated+=w*bool(gap)
                    chance+=w*min(.88,.28+.68*improve)*exp(-q.rival_bank*wait*gap)
                    if scores[rival]>=7 and change_in_finish(h,h2,buys):
                        risk+=w*(1.6 if scores[rival]>=9 else .7 if scores[rival]==8 else .22)
                self.quote_scored+=1
                self.quote_dominated_mass+=dominated
                self.quote_expanded+=count>prt[outgoing] and chance>0.
                if chance<p.minimum*.12:continue
                value=chance*(own+p.premium*.16*(count-1)-q.own_bank*grace)
                value-=q.pressure*self.deal.risk*p.protection*risk
                if value>.075:yield value,take

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return BankQuoteBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),quote=configure(cfg["bank_quote"]))
