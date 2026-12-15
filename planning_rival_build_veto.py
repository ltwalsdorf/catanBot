"""Avoid funding the active rival's actual point-build portfolio with a fair reply."""
from math import exp,isfinite

from planning_fair_build import position,funds,risk
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS

ARCH="planning-rival-build-veto-v1"
REJECT=Action("reject")
THRESHOLDS=(.45,.7)


def shortage(hand,k):
    return sum(max(0,c-x) for x,c in zip(hand,COSTS[k]))


def public_probability(v,w):
    o=v.offer
    ks=position(v.buildings,v.roads,o.maker)
    x=(1.,v.scores[o.maker]/10,v.hand_sizes[o.maker]/10,int("city" in ks),
       int("settlement" in ks),v.development_sizes[o.maker]/5)
    return 1/(1+exp(-max(-40,min(40,sum(a*b for a,b in zip(x,w))))))


def case(bot,v,a,queued,w):
    o=v.offer
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
            or a.kind!="accept" or REJECT not in v.actions or o is None or o.target!=v.seat
            or o.maker!=active_seat(v) or o.maker==v.seat or sum(o.give)!=1 or sum(o.take)!=1):
        return None
    after=change(v.hand,o.take,o.give)
    ks=position(v.buildings,v.roads,v.seat)
    if funds(after,ks)-funds(v.hand,ks) or v.scores[v.seat]>=9:
        return None
    if not position(v.buildings,v.roads,o.maker):
        return None
    improving=max((shortage(v.hand,k)-shortage(after,k) for k in ks),default=0)
    dev=v.development_remaining and shortage(after,"buy")==0 and shortage(v.hand,"buy")>0
    credit=.23*max(0,improving)+.26*bool(dev)
    # Maker can immediately spend. Discount a materially trailing maker
    # and penalize a maker positioned to approach victory.
    gap=max(v.scores)-v.scores[o.maker]
    urgency=(1+.14*max(0,v.scores[o.maker]-6))*(1-.12*min(3,gap))
    p=risk(bot,v)
    return (None if p is None else urgency*p-credit, urgency*public_probability(v,w)-credit, credit)


def select(a,info,mode,cut):
    if info is None:return a
    s=info[mode]
    return REJECT if s is not None and s>=cut else a


class RivalBuildVetoBot(WinningOfferBot):
    def __init__(self,*args,offer,veto):
        super().__init__(*args,offer=offer)
        self.mode,self.cut,self.public_weights=veto
        self.veto_info=None

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        info=case(self,v,a,queued,self.public_weights)
        b=select(a,info,self.mode,self.cut)
        self.veto_info=(a,b,info) if info is not None else None
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    opts=c["veto"]
    mode,cut,w=opts["mode"],opts["cut"],opts["public_weights"]
    if type(mode) is not int or mode not in (0,1) or len(w)!=6 or any(
        type(x) not in (float,int) or not isfinite(x) or abs(x)>25 for x in (*w,cut)):
        raise ValueError("Invalid rival build veto")
    return RivalBuildVetoBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),veto=(mode,cut,tuple(w)))
