"""Value a second setup site by spending for an early city and reinvesting its output into two development cards."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite

from board import TOUCHES
from planning_snake import board_features,pair_value
from planning_winning_offer import (WinningOfferBot, parameters, policy as previous,
    read_cards, read_commit, read_counter, read_defense, read_monopoly, read_offer,
    read_premium, read_snake)

ARCH="planning-draft-city-reinvestment-v1"
CITY=(0,2,3)  # sheep, grain, ore
DEVELOPMENT=(2,2,2)
JOINT=tuple(a+b for a,b in zip(CITY,DEVELOPMENT))


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"upgrade","weight"}:
        raise ValueError("Invalid reinvestment settings")
    u,w=raw["upgrade"],raw["weight"]
    if type(u) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=12:
        raise ValueError("Invalid reinvestment weights")
    return u,w


@lru_cache(maxsize=24576)
def payouts(board,sites):
    rows=[[0]*3 for _ in range(13)]
    for s in sites:
        for tile in TOUCHES[s]:
            r=board.resources[tile];n=board.numbers[tile]
            if r is not None and r>=2 and n and n!=7:
                rows[n][r-2]+=1
    mass=defaultdict(int)
    for n in range(2,13):
        mass[tuple(rows[n])]+=6-abs(7-n)
    return tuple(sorted(mass.items()))


@lru_cache(maxsize=16384)
def cycle(initial,profile,cap):
    """Four natural production rolls, clipped on exact recipe needs."""
    states={tuple(min(x,l) for x,l in zip(initial,cap)):1}
    for _ in range(4):
        out=defaultdict(int)
        for h,w in states.items():
            for d,n in profile:
                out[tuple(min(x+y,l) for x,y,l in zip(h,d,cap))]+=w*n
        states=out
    return tuple(sorted(states.items()))


@lru_cache(maxsize=12288)
def route(board,first,second,upgraded):
    launch=[0]*3
    for tile in TOUCHES[second]:
        r=board.resources[tile]
        if r is not None and r>=2:
            launch[r-2]+=1
    base=payouts(board,(first,second))
    post=tuple(payouts(board,(first,second,x)) for x in (first,second)) if upgraded else (base,)
    city=dev=0
    for hand,mass in cycle(tuple(launch),base,JOINT):
        if all(x>=y for x,y in zip(hand,CITY)):
            city+=mass
            remainder=tuple(x-y for x,y in zip(hand,CITY))
            funded=max(dict(cycle(remainder,p,DEVELOPMENT)).get(DEVELOPMENT,0) for p in post)
            dev+=mass*funded
    return city/36**4,dev/36**8


class CityReinvestmentBot(WinningOfferBot):
    def __init__(self,*args,offer,draft_city_reinvestment):
        super().__init__(*args,offer=offer)
        self.draft_city_reinvestment=draft_city_reinvestment
        self.draft_change=None

    def choose(self,v):
        self.draft_change=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        upgrade,w=self.draft_city_reinvestment
        if (not w or locked or self.last_certificate or self.last_winning_quote
                or v.phase!="setup_settlement" or a.kind!="settlement"):
            return a
        own=[i for i,b in enumerate(v.buildings) if b and b[0]==v.seat]
        if len(own)!=1:
            return a
        f=own[0]
        p=board_features(v.board)
        def prior(x):
            return self.score(v,x)+self.lookahead.forecast*pair_value(p,f,x.args[0],self.lookahead)
        old=prior(a)
        shortlist=sorted(((prior(x)-old,x) for x in v.actions if x.kind=="settlement" and x!=a),
                         key=lambda y:(-y[0],y[1].args))[:8]
        def value(x):
            c,d=route(v.board,f,x.args[0],upgrade)
            return .35*c+.65*d
        initial=value(a)
        ranked=[(g+w*(value(x)-initial),x) for g,x in shortlist if g>=-2.4]
        gain,selected=max(ranked,default=(0,a),key=lambda row:(row[0],-row[1].args[0]))
        if gain<.025:
            selected=a
        self.draft_change=(a,selected)
        return selected


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:
        return previous(seed,seat,model)
    return CityReinvestmentBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        draft_city_reinvestment=settings(model["draft_city_reinvestment"]))
