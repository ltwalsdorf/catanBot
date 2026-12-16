"""Price a premium gained off-turn by the actual recipe a first seven can disrupt."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from planning_payout_race import payouts
from planning_trade_defense import active_seat,payer_bundles
from planning_trade_wait_risk import first_loss
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS
from weighted_bot import position_build_objectives

ARCH="planning-trade-recipe-retention-v1"


def settings(c):
    if type(c) is not dict or set(c)!={"recipe","weight"}:
        raise ValueError("Invalid trade retention settings")
    m,w=c["recipe"],c["weight"]
    if type(m) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=7:
        raise ValueError("Invalid trade retention gain")
    return m,w


def best_gap_value(hand,goals,remaining):
    # For each goal the best legal discard retains as many relevant cards as
    # possible. The chosen discard may specialize in any one currently legal goal.
    return max((q/(1+sum(cost)-min(remaining,sum(min(n,c) for n,c in zip(hand,cost))))**2
                for cost,q in goals),default=0.)


@lru_cache(maxsize=24000)
def loss(hand,horizon,hist,goals):
    if not horizon:return 0.
    n=sum(hand)
    at_seven=(best_gap_value(hand,goals,n)-best_gap_value(hand,goals,n-n//2))/6 if n>7 else 0.
    return at_seven+sum(w*loss(tuple(a+b for a,b in zip(hand,x)),horizon-1,hist,goals)/36.
                        for x,w in hist)


@lru_cache(maxsize=4096)
def histograms(board,b,bank,robber,seat):
    hx=Counter();hn=Counter()
    for roll,bundles in enumerate(payouts(board,b,bank,robber),2):
        if roll==7:continue
        x=bundles[seat];w=6-abs(7-roll)
        hx[x]+=w;hn[sum(x)]+=w
    return tuple(sorted(hx.items())),tuple(sorted(hn.items()))


def context(bot,v,a,locked):
    d=(v.seat-active_seat(v))%4
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
        or not d or not v.offer or v.scores[v.seat]>=8 or max(v.scores)>=9 or a.kind!="accept"):
        return None
    fallback=Action("reject")
    if fallback not in v.actions:return None
    rival,give,take=payer_bundles(v.offer,v.seat)
    if sum(take)<=sum(give) or not 5<=sum(v.hand)+sum(take)-sum(give)<=12:return None
    after=change(v.hand,give,take)
    weights={"city":1.,"settlement":.90,"buy":.56}
    goals=tuple((COSTS[k],weights[k]) for k,w in position_build_objectives(v.buildings,v.roads,v.seat)
                if k in weights and (k!="settlement" or w>=4) and (k!="buy" or v.development_remaining))
    if not goals:return None
    hx,hn=histograms(v.board,v.buildings,v.bank,v.robber,v.seat)
    if not hx:return None
    card=first_loss(sum(after),d,hn)-first_loss(sum(v.hand),d,hn)
    exact=loss(after,d,hx,goals)-loss(v.hand,d,hx,goals)
    # Nominal assumes each lost card has the same portfolio opportunity cost.
    return fallback,bot.own_value(v,rival,give,take),.28*card,exact


class RecipeRetentionBot(WinningOfferBot):
    def __init__(self,*args,offer,trade_recipe_retention):
        super().__init__(*args,offer=offer)
        self.trade_recipe_retention=trade_recipe_retention
        self.retention_info=None

    def choose(self,v):
        lock=bool(self.cert_queue)
        a=super().choose(v)
        self.retention_info=None
        recipe,w=self.trade_recipe_retention
        if not w:return a
        row=context(self,v,a,lock)
        if row is None:return a
        fallback,value,nominal,exact=row
        risk=exact if recipe else nominal
        b=fallback if risk>.015 and w*risk>max(.08,value) else a
        self.retention_info=(a,b,nominal,exact,value)
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return previous(seed,seat,c)
    return RecipeRetentionBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),trade_recipe_retention=settings(c["trade_recipe_retention"]))
