"""Price a newly acquired port by whether it can fund the next build."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite

from planning_certified_finish import advance,initial
from planning_payout_race import payouts
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import position_build_objectives

ARCH="planning-settlement-port-use-v1"


def settings(cfg):
    mode,w=cfg["acquire"],cfg["weight"]
    if type(mode) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=24:
        raise ValueError("Invalid settlement port settings")
    return mode,w


def affordable(h,c):
    return all(x>=y for x,y in zip(h,c))


@lru_cache(maxsize=65536)
def ready(h,goals,rates,stock):
    """Best directly funded or single-exchange funded recipe; pay only surplus."""
    best=0.
    for c,w in goals:
        if affordable(h,c):
            best=max(best,w)
            continue
        miss=[i for i in range(5) if h[i]<c[i]]
        if len(miss)!=1:continue
        m=miss[0]
        if h[m]+1!=c[m] or not stock[m]:continue
        rate=min((rates[i] for i in range(5) if i!=m and h[i]-c[i]>=rates[i]),default=5)
        if rate<=4:best=max(best,w*(.94-.09*(rate-2)))
    return best


@lru_cache(maxsize=4096)
def dist(h,draws,caps):
    d={tuple(min(x,z) for x,z in zip(h,caps)):1.}
    for _ in range(3):
        nxt=defaultdict(float)
        for a,p in d.items():
            for b,w in draws:
                row=tuple(min(x+y,z) for x,y,z in zip(a,b,caps))
                nxt[row]+=p*w/36
        d=nxt
    return tuple(d.items())


def rates(v,b):
    return tuple(bank_rate(v.board.ports,b,v.seat,r) for r in range(5))


def forecast(v,state,rr):
    p=v.seat
    values={"city":1.,"settlement":.94,"buy":.50}
    goals=tuple((COSTS[k],values[k]) for k,w in position_build_objectives(state.buildings,state.roads,p)
                if k in values and (k!="settlement" or w>=4) and (k!="buy" or v.development_remaining))
    if not goals:return 0.
    hist=defaultdict(int)
    for n,row in enumerate(payouts(v.board,state.buildings,state.bank,v.robber),2):
        hist[row[p]]+=6-abs(7-n)
    caps=tuple(4+max(c[i] for c,_ in goals) for i in range(5))
    stock=tuple(bool(n) for n in state.bank)
    return sum(w*ready(h,goals,rr,stock) for h,w in dist(state.hand,tuple(sorted(hist.items())),caps))


class SettlementPortUseBot(WinningOfferBot):
    def __init__(self,*args,offer,settlement_port_use):
        super().__init__(*args,offer=offer)
        self.settlement_port_use=settlement_port_use
        self.port_use_info=None

    def choose(self,v):
        self.port_use_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        acquire,w=self.settlement_port_use
        if (not w or locked or self.last_certificate or self.last_winning_quote or
                v.phase!="main" or v.offer is not None or a.kind!="settlement" or v.scores[v.seat]>=8):
            return a
        base=self.score(v,a)
        if base>=100:return a
        ordered=[(a,base)]
        ordered.extend((x,z) for x in v.actions if x.kind=="settlement" and x!=a
                       and base-3.<=(z:=self.score(v,x))<100)
        if len(ordered)<2:return a
        root=initial(v)
        current=rates(v,root.buildings)
        states=[(x,z,advance(root,v.seat,v.board,x)) for x,z in ordered]
        states=[(x,z,s,rates(v,s.buildings)) for x,z,s in states
                if s.road_holder==states[0][2].road_holder]
        if len(states)<2 or len({r for x,z,s,r in states})<2:return a
        _,_,s0,r0=states[0]
        initial_score=forecast(v,s0,r0 if acquire else current)
        best,d=a,.025
        for x,z,s,r in states[1:]:
            benefit=forecast(v,s,r if acquire else current)-initial_score
            if benefit>0 and z-base+w*benefit>d:
                best,d=x,z-base+w*benefit
        self.port_use_info=(a,best)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return SettlementPortUseBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        settlement_port_use=settings(model["settlement_port_use"]))
