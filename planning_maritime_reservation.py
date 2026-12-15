"""Price premiums against what the recipient can actually get from the bank."""
from functools import lru_cache
from math import isfinite

from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate,covers
from weighted_bot import position_build_objectives,build_deficit

ARCH="planning-maritime-reservation-v1"


@lru_cache(maxsize=16384)
def progress(hand,goals):
    return max((w/(1+build_deficit(hand,cost))**2 for cost,w in goals),default=0.)


def advantage(hand,outgoing,take,stock,rates,goals):
    """How much better is the cheapest viable exact-resource substitute?"""
    if not stock[outgoing] or not covers(hand,take):
        return 0.
    player=tuple(x-y+(r==outgoing) for r,(x,y) in enumerate(zip(hand,take)))
    player_value=progress(player,goals)+.10*sum(player)
    best=player_value
    for r,rate in enumerate(rates):
        if r==outgoing or hand[r]<rate:
            continue
        end=tuple(x-(i==r)*rate+(i==outgoing) for i,x in enumerate(hand))
        best=max(best,progress(end,goals)+.10*sum(end))
    return best-player_value


def configure(c):
    if not isinstance(c,dict) or set(c)!={"bank","weight"}:
        raise ValueError("Invalid maritime reservation settings")
    m,w=c["bank"],c["weight"]
    if m not in ("ports","four") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=6:
        raise ValueError("Invalid maritime reservation values")
    return m,w


class MaritimeReservationBot(WinningOfferBot):
    def __init__(self,*args,offer,maritime_reservation):
        super().__init__(*args,offer=offer)
        self.maritime_reservation=maritime_reservation
        self.reservation_info=[]
        self.reservation_shield=False

    def choose(self,v):
        self.reservation_info=[]
        self.reservation_shield=bool(self.cert_queue)
        return super().choose(v)

    def premium_options(self,v,rival,outgoing,hint,proactive=False):
        original=tuple(super().premium_options(v,rival,outgoing,hint,proactive))
        mode,w=self.maritime_reservation
        if (not original or not w or self.reservation_shield or v.phase!="main"
                or max(v.scores)>=8 or not v.bank[outgoing]):
            yield from original
            return
        rates=tuple(bank_rate(v.board.ports,v.buildings,rival,r) for r in range(5)) if mode=="ports" else (4,)*5
        goals=tuple((COSTS[k],value) for k,value in position_build_objectives(v.buildings,v.roads,rival)
                    if k!="buy" or v.development_remaining)
        belief=self.beliefs(rival)
        eligible=sorted(((h,p) for h,p in belief.items() if not hint or covers(h,hint)),
                        key=lambda row:-row[1])[:16]
        for value,take in original:
            payable=[(h,p) for h,p in eligible if covers(h,take)]
            mass=sum(p for _,p in payable)
            a=sum(p*advantage(h,outgoing,take,v.bank,rates,goals) for h,p in payable)/max(mass,1e-12)
            revised=value/(1+w*a)
            if a>1e-8:
                self.reservation_info.append((rival,outgoing,take,round(a,7)))
            if revised>.075:
                yield revised,take


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return MaritimeReservationBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),maritime_reservation=configure(c["maritime_reservation"]))
