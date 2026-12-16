"""Price first-seven exposure on ordinary trades made away from your turn."""
from collections import Counter
from functools import lru_cache
from math import isfinite
from board import TILES
from planning_trade_defense import active_seat,payer_bundles
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action

ARCH="planning-trade-wait-risk-v1"
WEIGHTS=(.8,2.4,5.)

def configure(c):
    if (type(c) is not dict or set(c)!={"mode","weight"} or c["mode"] not in ("forecast","immediate")
        or type(c["weight"]) not in (int,float) or not isfinite(c["weight"]) or not 0<=c["weight"]<=6):
        raise ValueError("Invalid trade waiting-risk settings")
    return c["mode"],c["weight"]

@lru_cache(maxsize=4096)
def income(board,buildings,bank,robber,seat):
    counts=Counter()
    for roll in (2,3,4,5,6,8,9,10,11,12):
        own=[0]*5;other=[0]*5
        for i,sites in enumerate(TILES):
            r=board.resources[i]
            if i==robber or r is None or board.numbers[i]!=roll:continue
            for j in sites:
                if (b:=buildings[j]):(own if b[0]==seat else other)[r]+=b[1]
        total=sum(n if n+m<=stock else min(n,stock) if not m else 0
                  for n,m,stock in zip(own,other,bank))
        counts[total]+=6-abs(7-roll)
    return tuple(sorted(counts.items()))

@lru_cache(maxsize=12000)
def first_loss(n,horizon,dist):
    if not horizon:return 0.
    loss=(n//2)/6 if n>7 else 0.
    return loss+sum(w*first_loss(n+inc,horizon-1,dist) for inc,w in dist)/36.

def case(bot,v,a,queued):
    d=(v.seat-active_seat(v))%4
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
        or v.offer is None or not d or v.scores[v.seat]>=9 or max(v.scores)>=9
        or a.kind not in ("accept","confirm")):
        return None
    # The trader can discard even when they roll a seven themselves, before
    # their paid-build menu opens. They cannot spend during the intervening rolls.
    fallback=Action("reject" if a.kind=="accept" else "cancel")
    if fallback not in v.actions:return None
    rival,give,take=payer_bundles(v.offer,v.seat)
    delta=sum(take)-sum(give)
    n=sum(v.hand)
    if delta<=0 or n+delta<5:return None
    base=bot.own_value(v,rival,give,take)
    dist=income(v.board,v.buildings,v.bank,v.robber,v.seat)
    d1=first_loss(n+delta,d,dist)-first_loss(n,d,dist)
    d0=first_loss(n+delta,d,((0,30),))-first_loss(n,d,((0,30),))
    return fallback,base,d1,d0

def select(a,info,mode,w):
    if not info or not w:return a
    fallback,base,v,f=info
    loss=v if mode=="forecast" else f
    return fallback if loss>.02 and w*loss>max(.08,base) else a

class TradeWaitRiskBot(WinningOfferBot):
    def __init__(self,*args,offer,wait_risk):
        super().__init__(*args,offer=offer)
        self.wait_risk=wait_risk
        self.wait_info=None

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.wait_info=None
        if not self.wait_risk[1]:return a
        info=case(self,v,a,queued)
        if info is None:return a
        b=select(a,info,*self.wait_risk)
        self.wait_info=(a,b,info)
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return TradeWaitRiskBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),wait_risk=configure(c["wait_risk"]))
