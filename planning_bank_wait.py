"""Defer non-funding maritime trades if waiting leaves a better project portfolio."""
from math import isfinite
from planning_discard_horizon import draws,horizon
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-bank-wait-v1"
END=Action("end")

def settings(c):
    if not isinstance(c,dict) or set(c)!={"joint","cut"} or type(c["joint"]) is not bool:
        raise ValueError("Invalid bank wait config")
    w=c["cut"]
    if type(w) not in (float,int) or not isfinite(w) or not 0<=w<=2:
        raise ValueError("Invalid bank wait cutoff")
    return c["joint"],w

def portfolio(h,goals):
    return max((w/(1+build_deficit(h,c))**2 for c,w in goals),default=0.)

def future(h,d,goals,joint):
    if joint:
        return sum(w*portfolio(tuple(x+j for x,j in zip(h,pay)),goals) for pay,w in horizon(d,4))
    # Same per-roll means and project scoring surface; no joint distribution.
    avg=tuple(min(cap,sum(p[r]*n for p,n in d)/9) for r,cap in enumerate((1,1,1,2,3)))
    return portfolio(tuple(x+y for x,y in zip(h,avg)),goals)

def evaluate(v,a,joint):
    s=v.seat
    goals=tuple((COSTS[k],w) for k,w in position_build_objectives(v.buildings,v.roads,s)
                if (k!="settlement" or w>=4) and (k!="buy" or v.development_remaining))
    if not goals:return None
    g,t=a.args
    rate=bank_rate(v.board.ports,v.buildings,s,g)
    h=tuple(x-rate*(i==g)+(i==t) for i,x in enumerate(v.hand))
    b=tuple(x+rate*(i==g)-(i==t) for i,x in enumerate(v.bank))
    if any(covers(h,c) for c,_ in goals):return None
    if not any(portfolio(h,((c,w),))>portfolio(v.hand,((c,w),)) for c,w in goals):return None
    hold=future(v.hand,draws(v.board,v.buildings,v.bank,s,v.robber),goals,joint)
    trade=future(h,draws(v.board,v.buildings,b,s,v.robber),goals,joint)
    # Same bounded penalty for both modes, not a simulated discard policy;
    # don't defer exchanges that materially reduce exposure to a seven.
    danger=.09*(max(0,sum(v.hand)-7)-max(0,sum(h)-7))
    return (hold-trade)-danger

class BankWaitBot(WinningOfferBot):
    def __init__(self,*args,offer,bank_wait):
        super().__init__(*args,offer=offer)
        self.bank_wait=bank_wait
        self.evaluations=0
        self.edits=0
    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        if (locked or self.last_certificate or self.last_winning_quote or v.phase!="main"
                or v.offer is not None or a.kind!="bank" or END not in v.actions
                or max(v.scores)>=9 or a not in v.actions
                or any(x.kind in ("city","settlement","buy","road","knight","plenty","roads","monopoly") for x in v.actions)):
            return a
        j,cut=self.bank_wait
        gain=evaluate(v,a,j)
        if gain is None:return a
        self.evaluations+=1
        if gain>cut:
            self.edits+=1
            return END
        return a

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return BankWaitBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),bank_wait=settings(c["bank_wait"]))
