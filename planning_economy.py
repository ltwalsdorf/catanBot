"""Estimate additional production and port efficiency after a legal build."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_cards import read_cards
from planning_snake import read_snake
from planning_snake_cards import SnakeCardBot, policy as older_policy
from planning_v2 import parameters
from simulator import bank_rate, COSTS


@dataclass(frozen=True)
class Economy:
    tempo: float
    growth: float
    variety: float
    city: float
    ports: float


def read_economy(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(Economy)}:
        raise ValueError("Invalid economic planner fields")
    if any(type(y) not in (int,float) or not isfinite(y) or not 0<=y<=8 for y in x.values()):
        raise ValueError("Invalid economic planner weights")
    return Economy(**x)


@lru_cache(maxsize=8192)
def economy(board,buildings,robber,seat):
    yield_rates=[0.0]*5
    grouped=[0.0]*13
    for tile,vertices in enumerate(TILES):
        number=board.numbers[tile]
        if not number:
            continue
        own=sum(b[1] for v in vertices if (b:=buildings[v]) and b[0]==seat)
        chance=(6-abs(7-number))/36
        available=0.42 if robber==tile else 1
        yield_rates[board.resources[tile]]+=own*chance*available
        grouped[number]+=own*available
    avg=sum(yield_rates)
    second=sum((6-abs(7-i))/36*n*n for i,n in enumerate(grouped) if n)
    exposure=max(0,second-avg*avg)
    rates=tuple(bank_rate(board.ports,buildings,seat,r) for r in range(5))
    return tuple(yield_rates),rates,exposure


@lru_cache(maxsize=16384)
def time_to_build(hand,income,rates,cost):
    # Fluid approximation: after n rolls, each surplus resource can be
    # independently converted at its actual port ratio. The same surplus
    # inventory cannot be spent toward multiple shortages.
    gaps=tuple(h-k for h,k in zip(hand,cost))
    def funded(t):
        budget=0
        for gap,d,r in zip(gaps,income,rates):
            amount=gap+t*d
            budget+=amount/r if amount>=0 else amount
        return budget>=0
    if funded(0):
        return 0
    lo,hi=0,32
    for _ in range(7):
        mid=(lo+hi)/2
        if funded(mid):
            hi=mid
        else:
            lo=mid
    return hi


def productivity(hand,income,rates,options,p):
    values=[]
    for kind,bias in options:
        time=time_to_build(hand,income,rates,COSTS[kind])
        values.append(bias/(1+time/4))
    return (max(values,default=0)+.35*sum(values)/max(1,len(values)))


class EconomyBot(SnakeCardBot):
    def __init__(self,seed,seat,base,snake,cards,config):
        super().__init__(seed,seat,base,snake,cards)
        self.econ=config

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        kind=action.kind
        p=self.econ
        if view.phase!="main" or kind not in ("city","settlement") or base>=1000 or not any((p.tempo,p.growth,p.variety,p.ports)):
            return base
        site,=action.args
        s=view.seat
        pos=list(view.buildings)
        pos[site]=(s,2 if kind=="city" else 1)
        updated=tuple(pos)
        now,ports,variance=economy(view.board,view.buildings,view.robber,s)
        later,new_ports,new_var=economy(view.board,updated,view.robber,s)
        left=tuple(a-b for a,b in zip(view.hand,COSTS[kind]))
        if p.tempo:
            goals=[]
            if (s,1) in pos and pos.count((s,2))<4:
                goals.append(("city",1+p.city))
            if pos.count((s,1))<5:
                # Distinguish the attractive resource kit even though the next
                # expansion may need a road before the site is available.
                goals.append(("settlement",.9))
            if view.development_remaining:
                goals.append(("buy",.66))
            goals=tuple(goals)
            advantage=productivity(left,later,new_ports,goals,p)-productivity(left,now,ports,goals,p)
        else:
            advantage=0
        scarcity=sum((b-a)/(.18+a) for a,b in zip(now,later))
        barter=sum(b*(1/n-1/k) for b,n,k in zip(later,new_ports,ports))
        diversify=(sum(later)-sum(now))-.12*max(0,new_var-variance)
        age=max(.30,1-.14*max(0,view.scores[s]-4))
        return base+age*(p.tempo*5*advantage+p.growth*scarcity+p.ports*6*barter+p.variety*diversify)


def policy(seed,seat,config):
    if config.get("architecture")!="planning-economy-v1":
        return older_policy(seed,seat,config)
    return EconomyBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                      read_cards(config["cards"]),read_economy(config["economy"]))
