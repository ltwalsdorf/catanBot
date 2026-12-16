"""Price enabling a development purchase when its buyer is one Knight from Largest Army."""
from math import isfinite

from planning_fair_build import funds,position
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,Game,covers

ARCH="planning-army-trade-risk-v1"
BUY=COSTS["buy"]
REJECT=Action("reject")


def settings(c):
    if type(c) is not dict or set(c)!={"army","cut"}:
        raise ValueError("Invalid army trade config")
    a,w=c["army"],c["cut"]
    if type(a) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<w<=1:
        raise ValueError("Invalid army trade threshold")
    return a,w


def enabled_probability(beliefs,offer):
    total=enabled=0.
    for h,w in beliefs.items():
        if w<=0 or not covers(h,offer.give):continue
        total+=w
        enabled+=w*(not covers(h,BUY) and covers(change(h,offer.give,offer.take),BUY))
    return enabled/total if total>=1e-6 else None


def multiplier(v,rival,army):
    if not army:return 1.
    ks=list(v.knights_played)
    if v.army_award==rival:return .70
    ks[rival]+=1
    if Game.award(ks,3,v.army_award)!=rival:return .80
    # Hidden rival hands and the remaining deck are exchangeable for this
    # prior; the actual next card and rival holdings are never inspected.
    own=sum(k=="knight" for k,_ in v.development)
    unknown=v.development_remaining+sum(v.development_sizes)-len(v.development)
    remain=max(0,14-sum(v.knights_played)-own)
    return 1.+min(1.,remain/max(1,unknown))*(1.7 if v.army_award==v.seat else 1.2)


def menu(bot,v,a,locked):
    o=v.offer
    if (locked or bot.last_certificate or bot.last_winning_quote or a.kind!="accept" or REJECT not in v.actions
        or v.phase!="main" or o is None or o.target!=v.seat or o.maker!=active_seat(v) or o.maker==v.seat
        or sum(o.give)!=1 or sum(o.take)!=1 or not v.development_remaining
        or v.scores[v.seat]>=8 or max(v.scores)>=9 or v.scores[o.maker]<4):
        return None
    # Incoming card to buyer must be a development-payment resource, and
    # their outgoing resource must not consume another such ingredient.
    if not any(a and b for a,b in zip(o.take,BUY)) or any(a and b for a,b in zip(o.give,BUY)):
        return None
    own=change(v.hand,o.take,o.give)
    kinds=position(v.buildings,v.roads,v.seat)
    if funds(own,kinds)-funds(v.hand,kinds) or (covers(own,BUY) and not covers(v.hand,BUY)):
        return None
    p=enabled_probability(bot.beliefs(o.maker),o)
    if p is None:return None
    own_credit=.12*max((sum(max(0,c-x) for c,x in zip(COSTS[k],v.hand))-
                      sum(max(0,c-x) for c,x in zip(COSTS[k],own)) for k in kinds),default=0)
    urgency=1.+.08*max(0,v.scores[o.maker]-5)-.07*min(3,max(v.scores)-v.scores[o.maker])
    return p,own_credit,urgency


class ArmyTradeRiskBot(WinningOfferBot):
    def __init__(self,*args,offer,army_trade_risk):
        super().__init__(*args,offer=offer)
        self.army_trade_risk=army_trade_risk
        self.army_risk_info=None

    def choose(self,v):
        lock=bool(self.cert_queue)
        a=super().choose(v)
        self.army_risk_info=None
        if self.army_trade_risk is None:return a
        row=menu(self,v,a,lock)
        if row is None:return a
        p,c,d=row
        mode,cut=self.army_trade_risk
        factor=multiplier(v,v.offer.maker,mode)
        b=REJECT if p*d*factor-c>=cut else a
        self.army_risk_info=(a,b,p,c,d,factor)
        return b


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return ArmyTradeRiskBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        army_trade_risk=settings(model["army_trade_risk"]))
