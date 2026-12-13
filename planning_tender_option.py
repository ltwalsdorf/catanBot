"""Substitute a different payment resource without cutting a quoted price."""
from math import isfinite

from planning_liquidity_option import lottery, option_value, production_claims
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import change
from simulator import Action, COSTS, bundle, covers
from weighted_bot import build_objectives

ARCH="planning-tender-option-v1"


def configure(c):
    if not isinstance(c,dict) or set(c)!={"floor","closure","focus","scope"}:
        raise ValueError("Invalid trade tender model")
    f,w,r,s=(c[k] for k in ("floor","closure","focus","scope"))
    if (any(type(x) not in (int,float) or not isfinite(x) for x in (f,w,r)) or
            not 0<=f<=.75 or not 0<=w<=6 or not 0<=r<=1 or s not in ("all","premium")):
        raise ValueError("Invalid trade tender bounds")
    return f,w,r,s


def payment_options(v,give,take):
    """Use exactly one card of a distinct legal resource; never change the request."""
    if sum(give)!=1:
        return ()
    return tuple(bundle([k]) for k,n in enumerate(v.hand) if n>=2 and not give[k] and not take[k])


def menu(bot,v,a,protected,before_offer,focus,scope):
    p=v.seat
    if (protected or bot.last_certificate or bot.last_winning_quote or before_offer==v.turn or
        v.phase!="main" or v.offer is not None or a.kind!="offer" or active_seat(v)!=p or
        v.scores[p]>=8 or max(v.scores)>=9 or Action("offer") not in v.actions):
        return ()
    q,give,take=a.args
    if q not in range(4) or q==p or not 1<=sum(take)<=3 or (scope=="premium" and sum(take)<2):
        return ()
    variants=payment_options(v,give,take)
    if not variants:
        return ()
    goals=tuple((k,w) for k,w in build_objectives(v)
                if (k!="buy" or v.development_remaining) and (k!="settlement" or w>=4))
    if not goals:
        return ()
    point_costs=tuple(COSTS[k] for k,w in goals if k in ("settlement","city"))
    table=production_claims(v.board,v.buildings,v.robber,p)
    dist=lottery(table,v.bank,2)
    h0=change(v.hand,give,take)
    val0=option_value(h0,goals,dist,2,focus)
    c0,r0=bot.rival_terms(v,q,give,take)
    b0=bot.own_value(v,q,give,take)
    rows=[]
    for g in variants:
        h=change(v.hand,g,take)
        if any(covers(h0,c) and not covers(h,c) for c in point_costs):
            continue
        val=option_value(h,goals,dist,2,focus)-val0
        if val<=0.:
            continue
        c,r=bot.rival_terms(v,q,g,take)
        b=bot.own_value(v,q,g,take)
        # Beliefs can be sparse. No switch to an implausible payer, a worse
        # concrete threat, or a trade the inherited scorer values below zero.
        if c<max(.07,c0-.15) or r>r0+.025 or b<=0. or b<b0-.22:
            continue
        rows.append((Action("offer",(q,g,take)),val,c-c0,b-b0,r-r0))
    return tuple(rows)


class TenderBot(WinningOfferBot):
    def __init__(self,*args,offer,tender):
        super().__init__(*args,offer=offer)
        self.tender=tender
        self.tender_queries=0
        self.tender_adjusted=0
        self.last_tender=()
        self.shadow_off=False

    def choose(self,v):
        self.last_tender=()
        before=self.last_offer
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.shadow_off:
            return a
        f,w,focus,scope=self.tender
        choices=menu(self,v,a,protected,before,focus,scope)
        if not choices:
            return a
        self.tender_queries+=1
        def grade(row):
            _,value,close,own,risk=row
            return value+w*close+.35*own-2.*risk
        chosen=max(choices,key=grade)
        val=grade(chosen)
        if val<=f:
            return a
        self.tender_adjusted+=1
        self.last_tender=(a,chosen[0],val)
        return chosen[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return TenderBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),tender=configure(cfg["tender_option"]))
