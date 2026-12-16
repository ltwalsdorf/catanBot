"""Rank ordinary build sites by payouts as an existing robber block can clear."""
from functools import lru_cache
from math import isfinite
from board import TOUCHES
from planning_bank_pressure import claims, payments
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS

ARCH="planning-robber-release-build-v1"
WEIGHTS=(1.2,3.6,7.2)

def configure(c):
    if (type(c) is not dict or set(c)!={"mode","weight"} or c["mode"] not in ("release","fixed")
        or type(c["weight"]) not in (int,float) or not isfinite(c["weight"]) or not 0<=c["weight"]<=8):
        raise ValueError("Invalid robber release build settings")
    return c["mode"],c["weight"]

def exposure(rolls):
    # On a 7 there is no payout. Conditional on a paying roll, only earlier
    # rolls can have cleared the original robber. Ignore Knights in both arms.
    return sum((5/6)**j for j in range(rolls))/rolls

def income(v,a,mode):
    seat=v.seat; ix=a.args[0]
    h=tuple(x-y for x,y in zip(v.hand,COSTS[a.kind]))
    stocks=tuple(x+y for x,y in zip(v.bank,COSTS[a.kind]))
    locked=claims(v.board,v.buildings,v.robber)
    cleared=claims(v.board,v.buildings,-1)
    # Eight-roll exposure; ignore both Knights and the relocated blocker.
    p=1. if mode=="fixed" else exposure(8)
    value=0.
    for prob,table,blocker in ((p,locked,v.robber),(1-p,cleared,-1)):
        grouped={}
        for t in TOUCHES[ix]:
            n=v.board.numbers[t];r=v.board.resources[t]
            if r is not None and n and n!=7 and t!=blocker:
                grouped[r,n]=grouped.get((r,n),0)+1
        for (r,n),amount in grouped.items():
            orig=table[r][n-2]
            future=list(orig);future[seat]+=amount
            added=payments(stocks[r],future)[seat]-payments(stocks[r],orig)[seat]
            value+=prob*added*(6-abs(7-n))*(.75+.25/(1+h[r]))/6
    return value

def menu(bot,v,a,queued,mode):
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
        or v.offer is not None or a.kind not in ("settlement","city") or v.scores[v.seat]>=9):
        return ()
    opts=[b for b in v.actions if b.kind==a.kind and b!=a]
    if not opts or not any(v.robber in TOUCHES[b.args[0]] for b in [a,*opts]):return ()
    ref=bot.score(v,a)
    if ref>=100:return ()
    center=income(v,a,mode)
    out=[]
    for b in opts:
        s=bot.score(v,b)
        if ref-4<=s<100:out.append((b,s-ref,income(v,b,mode)-center))
    return tuple(out)

def select(a,rows,w):
    if not rows or not w:return a
    b,g,d=max(rows,key=lambda z:(z[1]+w*z[2],z[0].args))
    return b if d>0 and g+w*d>.04 else a

class ReleaseBuildBot(WinningOfferBot):
    def __init__(self,*args,offer,release_build):
        super().__init__(*args,offer=offer)
        self.release_build=release_build
        self.release_info=None

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.release_info=None
        m,w=self.release_build
        if not w:return a
        rows=menu(self,v,a,queued,m)
        if not rows:return a
        b=select(a,rows,w)
        self.release_info=(a,b)
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return ReleaseBuildBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),release_build=configure(c["release_build"]))
