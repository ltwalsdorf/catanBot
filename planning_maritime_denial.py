"""Compare both sides of an incoming offer after the buyer's legal port alternatives."""
from functools import lru_cache
from math import isfinite

from planning_liquidity_option import production_claims
from planning_reciprocal_tempo import (ACCEPT, passive_payout, value,
    policy as older)
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, parameters, read_snake, read_cards,
    read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import change
from simulator import Action, COSTS, bank_rate, covers
from weighted_bot import position_build_objectives

ARCH="planning-maritime-denial-v1"
REJECT=Action("reject")


def configure(cfg):
    keys=("floor","market","tax","point")
    if not isinstance(cfg,dict) or set(cfg)!=set(keys):
        raise ValueError("Invalid maritime denial fields")
    f,m,t,p=(cfg[k] for k in keys)
    if (any(type(x) not in (int,float) or not isfinite(x) for x in (f,m,t,p)) or
        not 0<=f<=2 or not 0<=m<=1 or not 0<=t<=1 or not 0<=p<=2):
        raise ValueError("Invalid maritime denial range")
    return f,m,t,p


def goals(v,s):
    return tuple((k,w) for k,w in position_build_objectives(v.buildings,v.roads,s)
                 if k=="city" or k=="settlement" and w>=4
                 or k=="buy" and v.development_remaining)


def points(hand,projects):
    return any(k in ("city","settlement") and covers(hand,COSTS[k]) for k,_ in projects)


@lru_cache(maxsize=28000)
def outside(hand,bank,rates,projects,tax,point):
    """Best legal immediate project, with at most one bank exchange."""
    def u(cards):
        return value(cards,projects,())+point*points(cards,projects)
    base=u(hand)
    best=base
    take_best=0.
    point_reachable=points(hand,projects)
    for i,rate in enumerate(rates):
        if hand[i]<rate:continue
        paid=hand[:i]+(hand[i]-rate,)+hand[i+1:]
        for j,n in enumerate(bank):
            if i==j or n<=0:continue
            received=paid[:j]+(paid[j]+1,)+paid[j+1:]
            point_reachable|=points(received,projects)
            extra=u(received)-tax*(rate-1)
            if extra>best:best=extra
            take_best=max(take_best,extra-base)
    return base,best,point_reachable,take_best


def compare(bot,v,a,protected=False):
    o=v.offer
    if (protected or bot.last_certificate or bot.last_winning_quote or a!=ACCEPT or
        v.phase!="main" or o is None or o.target!=v.seat or o.maker!=active_seat(v) or
        v.turn<8 or max(v.scores)>=9 or bot.counter_seen or REJECT not in v.actions or
        sum(o.give)!=sum(o.take) or not covers(v.hand,o.take)):
        return ()
    if not (0<sum(o.give)<=3):return ()
    p,q=v.seat,o.maker
    own,peer=goals(v,p),goals(v,q)
    if not own or not any(k in ("city","settlement") for k,_ in peer):
        return ()
    after=change(v.hand,o.take,o.give)
    if points(after,own) and not points(v.hand,own):
        return ()
    support=sorted(((h,w) for h,w in bot.beliefs(q).items() if w>0 and covers(h,o.give)),
                   key=lambda hw:-hw[1])
    total=sum(w for _,w in support)
    if not total:return ()
    group=support[:14]
    if sum(w for _,w in group)<.55*total:return ()
    rates=tuple(bank_rate(v.board.ports,v.buildings,q,r) for r in range(5))
    draws=passive_payout(production_claims(v.board,v.buildings,v.robber,p),v.bank)
    mine=value(after,own,draws)-value(v.hand,own,draws)
    floor,market,tax,point=bot.maritime
    raw=adjusted=bank_replaces=0.
    for h,w in group:
        h1=change(h,o.give,o.take)
        base,reject,prepoint,_=outside(h,v.bank,rates,peer,tax,point)
        offer,accept,_,_=outside(h1,v.bank,rates,peer,tax,point)
        raw+=w*(offer-base)
        adjusted+=w*(accept-reject)
        bank_replaces+=w*(prepoint and not points(h,peer) and points(h1,peer))
    scale=1.+.35*max(-3,min(3,v.scores[q]-v.scores[p]))/3
    raw,adjusted,bank_replaces=(x/total for x in (raw,adjusted,bank_replaces))
    gap=1.1*scale*((1-market)*raw+market*adjusted)-mine
    return (gap,raw,adjusted,mine,bank_replaces,rates)


class MaritimeDenialBot(WinningOfferBot):
    def __init__(self,*args,offer,maritime):
        super().__init__(*args,offer=offer)
        self.maritime=maritime
        self.last_maritime=()
        self.maritime_checks=0
        self.maritime_changes=0

    def choose(self,v):
        self.last_maritime=()
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if a!=ACCEPT:return a
        self.maritime_checks+=1
        row=compare(self,v,a,lock)
        if not row or row[0]<=self.maritime[0]:return a
        self.maritime_changes+=1
        self.last_maritime=(a,REJECT,*row)
        return REJECT


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return MaritimeDenialBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),maritime=configure(cfg["maritime_denial"]))
