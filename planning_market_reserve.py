"""Activate legal self-funded construction plans when visible trade income is unlikely."""
from collections import deque
from math import exp,isfinite

from planning_sequence_reserve import decision,options
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-market-reserve-v1"
GAIN=5.
BASIC=4
FULL=12

def sigmoid(t):
    return 1/(1+exp(-max(-40,min(40,t))))


class Market:
    def __init__(self,seat):
        self.seat=seat
        self.turn=0
        self.h=deque()

    def observe(self,events):
        for e in events:
            if e.kind=="turn":
                self.turn+=1
                while self.h and self.turn-self.h[0][0]>16:self.h.popleft()
            elif e.kind in ("offer","counter","trade") and e.viewers is None:
                q=e.data[0]
                net=sum(q.take)-sum(q.give)
                s=self.seat
                own=(int(q.maker==s)-int(q.target==s))*net
                self.h.append((self.turn,e.kind,q.maker,q.target,own,abs(net)))

    def features(self,v):
        s=self.seat
        state=(1.,min(v.turn,100)/100,v.scores[s]/10,min(15,sum(v.hand))/15)
        quote=[x for x in self.h if x[1]!="trade" and s in x[2:4]]
        own=[x for x in self.h if x[1]=="trade" and s in x[2:4]]
        rival=[x for x in self.h if x[1]=="trade" and s not in x[2:4]]
        positive=[x for x in own if x[4]>0]
        return state+(min(6,len(quote))/6,min(6,sum(x[4]>0 for x in quote))/6,
            min(5,len(own))/5,min(5,len(positive))/5,
            min(6,sum(x[4] for x in positive))/6,
            min(5,sum(x[5]>0 for x in rival))/5,
            min(6,len(rival))/6,min(4,sum(v.turn-x[0]<=8 for x in positive))/4)


def probability(weights,x):
    return sigmoid(sum(a*b for a,b in zip(weights,x)))


class MarketReserveBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,market):
        super().__init__(seed,seat,*args,offer=offer)
        self.market_head,self.market_cut=market
        self.trade_market=Market(seat)
        self.market_turn=None
        self.market_info=None

    def observe(self,v):
        super().observe(v)
        self.trade_market.observe(v.events)

    def choose(self,v):
        locked=bool(self.cert_queue) or self.market_turn==v.turn
        a=super().choose(v)
        b=a
        self.market_info=None
        p=probability(self.market_head,self.trade_market.features(v))
        if p<=self.market_cut:
            rows=options(self,v,a,locked)
            b=decision(a,rows,2,GAIN)
            if rows:self.market_info=(a,b,p)
        if a!=b:self.market_turn=v.turn
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    m=c["market_reserve"]
    w,t=m["weights"],m["cut"]
    if (len(w) not in (BASIC,FULL) or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>30 for x in w)
            or type(t) not in (float,int) or not isfinite(t) or not 0<=t<=1):
        raise ValueError("Invalid market head")
    return MarketReserveBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),market=(tuple(w),t))
