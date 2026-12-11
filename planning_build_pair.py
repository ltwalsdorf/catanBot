"""Rerank settlements and cities using the next build they enable."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import INCIDENT, TILES, TOUCHES, settlement_site_open
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot, policy as earlier, read_monopoly
from planning_snake import read_snake
from planning_v2 import parameters, production
from simulator import COSTS, bank_rate


@dataclass(frozen=True)
class BuildPair:
    sequence: float
    production: float
    contest: float
    ports: float
    city: float


def read_pair(data):
    if not isinstance(data,dict) or set(data)!={f.name for f in fields(BuildPair)}:
        raise ValueError("Invalid build pair fields")
    if any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=5 for v in data.values()):
        raise ValueError("Invalid build pair weights")
    return BuildPair(**data)


@lru_cache(maxsize=4096)
def roll_outcomes(board,buildings,robber,seat,bank):
    """Map non-seven rolls to exact card receipts and remaining public bank stock."""
    result=[]
    for number in range(2,13):
        if number==7:
            continue
        claims=[[0]*5 for _ in range(4)]
        for t,n in enumerate(board.numbers):
            if n!=number or t==robber:
                continue
            r=board.resources[t]
            for v in TILES[t]:
                if b:=buildings[v]:
                    claims[b[0]][r]+=b[1]
        left=[]
        for r,stock in enumerate(bank):
            owing=[p[r] for p in claims if p[r]]
            if sum(owing)>stock:
                for p in claims:
                    p[r]=min(p[r],stock) if len(owing)==1 else 0
            left.append(stock-sum(p[r] for p in claims))
        result.append((6-abs(7-number),tuple(claims[seat]),tuple(left)))
    return tuple(result)


@lru_cache(maxsize=4096)
def successors(board,buildings,roads,seat):
    def quality(site):
        return sum(6-abs(7-board.numbers[t]) for t in TOUCHES[site] if board.numbers[t])/15
    cities=[quality(i) for i,b in enumerate(buildings) if b==(seat,1)]
    settlements=[quality(i) for i,b in enumerate(buildings) if b is None
                 and any(roads[e]==seat for e in INCIDENT[i]) and settlement_site_open(buildings,i)]
    opts=[]
    if cities and buildings.count((seat,2))<4:
        opts.append(("city",max(cities)))
    if settlements and buildings.count((seat,1))<5:
        opts.append(("settlement",max(settlements)))
    return tuple(opts)


def remaining_cost(hand,bank,rates,cost,ports):
    missing=sum(max(0,c-h) for h,c in zip(hand,cost))
    if ports and missing and any(h<c and b for h,c,b in zip(hand,cost,bank)):
        spare=any(h-c>=n for h,c,n in zip(hand,cost,rates))
        return missing-ports*spare
    return missing


class BuildPairBot(MonopolyBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly,pair):
        super().__init__(seed,seat,base,snake,cards,trade,monopoly)
        self.pair=pair

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        p=self.pair
        if base>=100 or view.phase!="main" or action.kind not in ("city","settlement"):
            return base
        if not any((p.sequence,p.production,p.contest,p.ports,p.city)):
            return base
        seat=view.seat
        k=action.kind
        v,=action.args
        after=list(view.buildings)
        after[v]=(seat,2 if k=="city" else 1)
        after=tuple(after)
        own=view.scores[seat]
        cash=tuple(h-c for h,c in zip(view.hand,COSTS[k]))
        stock=tuple(h+c for h,c in zip(view.bank,COSTS[k]))
        rates=tuple(bank_rate(view.board.ports,after,seat,r) for r in range(5))
        old_rates=tuple(bank_rate(view.board.ports,view.buildings,seat,r) for r in range(5))
        outcomes=successors(view.board,after,view.roads,seat) if p.sequence else ()
        forecast=0.
        if outcomes:
            options=tuple((COSTS[kind],.90+.40*quality+.15*p.city*(kind=="city"))
                          for kind,quality in outcomes)
            convert=min(1.,p.ports/2)
            for mass,cards,bank in roll_outcomes(view.board,after,view.robber,seat,stock):
                hand=tuple(h+g for h,g in zip(cash,cards))
                forecast+=mass*max(value/(1+remaining_cost(hand,bank,rates,cost,convert))**2
                                   for cost,value in options)/36
        own_rates=production(view.board,view.buildings,view.robber)[seat]
        income=0.
        for t in TOUCHES[v]:
            n=view.board.numbers[t]
            if n:
                r=view.board.resources[t]
                income+=(6-abs(7-n))*(.4 if t==view.robber else 1)/(36*(.55+2*own_rates[r]))
        contended=any(view.roads[e] is not None and view.roads[e]!=seat for e in INCIDENT[v])
        port_gain=sum((old-new)*(.65+own_rates[r]) for r,(old,new) in enumerate(zip(old_rates,rates)))/4
        early=1-.10*max(0,own-4)
        return base+p.sequence*2.5*forecast+early*(p.production*3*income+p.ports*port_gain+p.contest*(k=="settlement" and contended))


def policy(seed,seat,config):
    if config.get("architecture")!="planning-build-pair-v1":
        return earlier(seed,seat,config)
    return BuildPairBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                        read_cards(config["cards"]),read_counter(config["counteroffer"]),
                        read_monopoly(config["monopoly"]),read_pair(config["build_pair"]))
