"""Rank same-price recipients by payout-conditioned risk at their next turn."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_fair_build import position
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,ZERO,covers

ARCH="planning-trade-roll-recipient-v1"
FLOORS=(.06,.16)
CAP=(1,1,1,2,3)


def clipped(h,p):
    return tuple(min(k,x+y) for x,y,k in zip(h,p,CAP))


@lru_cache(maxsize=5000)
def payouts(board,buildings,bank,robber,seat,steps):
    """Fixed board, stock and robber, actual per-number resource bundles."""
    roll=Counter()
    for n in range(2,13):
        own=[0]*5
        opp=[0]*5
        for j,r in enumerate(board.resources):
            if r is None or j==robber or board.numbers[j]!=n:continue
            for v in TILES[j]:
                if (b:=buildings[v]):
                    (own if b[0]==seat else opp)[r]+=b[1]
        roll[tuple(x if x+y<=k else min(x,k) if not y else 0
                   for x,y,k in zip(own,opp,bank))]+=6-abs(7-n)
    d={ZERO:1}
    for _ in range(steps):
        next0=Counter()
        for h,w in d.items():
            for p,v in roll.items():next0[clipped(h,p)]+=w*v
        d=next0
    return tuple(d.items())


@lru_cache(maxsize=16000)
def grant(before,after,goals,dist):
    total=0
    for p,w in dist:
        b=clipped(before,p)
        a=clipped(after,p)
        portfolio0={k for k in goals if covers(b,COSTS[k])}
        portfolio1={k for k in goals if covers(a,COSTS[k])}
        total+=w*bool(portfolio1-portfolio0)
    return total/sum(w for _,w in dist)


def measures(bot,v,seat,give,take):
    beliefs=bot.beliefs(seat)
    normal=sum(beliefs.values())
    if normal<=0:return None
    goals=position(v.buildings,v.roads,seat)
    horizon=(seat-v.seat)%4
    d=payouts(v.board,v.buildings,v.bank,v.robber,seat,horizon) if goals else ((ZERO,1),)
    pay=current=future=0.
    for h,w in beliefs.items():
        if w<=0 or not covers(h,take):continue
        p=w/normal
        pay+=p
        if not goals:continue
        after=clipped(change(h,take,give),ZERO)
        before=clipped(h,ZERO)
        current+=p*grant(before,after,goals,((ZERO,1),))
        future+=p*grant(before,after,goals,d)
    return pay,current,future


def menu(bot,v,a,protected):
    if (protected or v.phase!="main" or v.offer is not None or active_seat(v)!=v.seat
            or a.kind!="offer" or Action("offer") not in v.actions or v.scores[v.seat]>=9):
        return None
    target,give,take=a.args
    if target not in range(4) or target==v.seat or not covers(v.hand,give):return None
    orig=measures(bot,v,target,give,take)
    if orig is None:return None
    rows=[]
    for p in range(4):
        if p in (v.seat,target) or v.scores[p]>max(v.scores[target],6) or v.scores[p]>=9:
            continue
        m=measures(bot,v,p,give,take)
        if m is None or m[0]<max(.22,orig[0]-.08):continue
        rows.append((p,m))
    if not rows:return None
    return target,orig,tuple(rows)


def pick(v,a,info,mode,floor):
    if not info:return a
    target,orig,rows=info
    def cost(p,r):
        urgency=(.65+.07*v.scores[p])/(1+.10*((p-v.seat)%4-1))
        return urgency*r[mode]-.35*r[0]
    baseline=cost(target,orig)
    item=min(rows,key=lambda rl:(cost(*rl),rl[0]))
    if baseline-cost(*item)<floor:return a
    return Action("offer",(item[0],*a.args[1:]))


class TradeRollRecipientBot(WinningOfferBot):
    def __init__(self,*args,offer,route):
        super().__init__(*args,offer=offer)
        self.route_mode,self.route_floor=route
        self.route_info=None

    def choose(self,v):
        prior=self.last_offer
        pending=bool(self.cert_queue)
        a=super().choose(v)
        info=menu(self,v,a,prior==v.turn or pending or self.last_winning_quote or self.last_certificate)
        b=pick(v,a,info,self.route_mode,self.route_floor)
        self.route_info=(a,b,info) if info else None
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    p=c["recipient_roll"]
    mode,floor=p["mode"],p["floor"]
    if type(mode) is not int or mode not in (1,2) or type(floor) not in (int,float) or not isfinite(floor) or not 0<floor<=1:
        raise ValueError("Invalid recipient forecast")
    return TradeRollRecipientBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),route=(mode,floor))
