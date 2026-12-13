"""Spend Monopoly for an immediate build or to slow a leading rival."""
from dataclasses import dataclass, fields
from math import isfinite

from planning_cards import read_cards
from planning_counteroffer import CounterofferBot, policy as older_policy, read_counter
from planning_snake import read_snake
from planning_v2 import parameters, production
from simulator import COSTS, SEATS, bank_rate, covers
from weighted_bot import build_deficit, position_build_objectives


@dataclass(frozen=True)
class Monopoly:
    conversion: float
    denial: float
    surplus: float
    patience: float
    early: float


def read_monopoly(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(Monopoly)}:
        raise ValueError("Invalid Monopoly fields")
    if any(type(y) not in (int,float) or not isfinite(y) or not 0<=y<=8 for y in x.values()):
        raise ValueError("Invalid Monopoly weights")
    return Monopoly(**x)


def take_count(view,resource):
    # Each resource has 19 copies. Own cards and bank inventory are visible.
    return max(0,19-view.bank[resource]-view.hand[resource])


def options(view,seat):
    return tuple((kind,weight) for kind,weight in position_build_objectives(view.buildings,view.roads,seat)
                 if kind not in ("road",) and (kind!="buy" or view.development_remaining)
                 and (kind!="settlement" or weight>=4))


def gained_value(before,after,goals):
    return max((w*((1+build_deficit(after,COSTS[k]))**-2-(1+build_deficit(before,COSTS[k]))**-2)
                for k,w in goals),default=0)


def swap_out(view,hand,resource,bank_rate_in,gates):
    possibilities=[]
    for take in range(5):
        if take==resource or not view.bank[take]:
            continue
        nxt=list(hand)
        nxt[resource]-=bank_rate_in
        nxt[take]+=1
        possibilities.append(gained_value(view.hand,tuple(nxt),gates))
    return max(possibilities,default=0)


class MonopolyBot(CounterofferBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly):
        super().__init__(seed,seat,base,snake,cards,trade)
        self.mono=monopoly

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        cfg=self.mono
        if action.kind!="monopoly" or not any((cfg.conversion,cfg.denial,cfg.surplus,cfg.patience,cfg.early)):
            return base
        r,=action.args
        seat=view.seat
        n=take_count(view,r)
        if not n:
            return -10.
        own=view.scores[seat]
        result=tuple(v+(n if i==r else 0) for i,v in enumerate(view.hand))
        goals=options(view,seat)
        makes_build=any(k in ("settlement","city") and not covers(view.hand,COSTS[k]) and covers(result,COSTS[k])
                        for k,_ in goals)
        if own>=9 and makes_build and view.phase=="main":
            return 920+n*.01
        rates=production(view.board,view.buildings,view.robber)[seat]
        direct=gained_value(view.hand,result,goals)
        rate=bank_rate(view.board.ports,view.buildings,seat,r)
        indirect=swap_out(view,result,r,rate,goals) if result[r]>=rate else 0.
        effective=max(direct,.6*indirect)
        future=max(0,result[r]-3)/rate
        denial=0.
        if cfg.denial:
            for rival in SEATS:
                if rival==seat or view.scores[rival]<7:
                    continue
                estimate=self._expected(rival)
                after=list(estimate)
                after[r]=0
                w=(view.scores[rival]-6)/3
                denial+=w*(gained_value(tuple(after),estimate,options(view,rival))+.12*estimate[r])
        pressure=max(view.scores[i] for i in SEATS if i!=seat)
        hold=cfg.patience*(1.2-.12*max(0,pressure-6)-.14*max(0,own-6))
        if view.phase=="roll":
            hold+=cfg.early*(1.0+.13*max(0,sum(result)-7))
            effective*=.65
        margin=.38*n+cfg.conversion*effective+cfg.denial*denial+cfg.surplus*(future+.2*n/(1+4*rates[r]))-hold
        return margin


def policy(seed,seat,config):
    if config.get("architecture")!="planning-monopoly-v1":
        return older_policy(seed,seat,config)
    return MonopolyBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                       read_cards(config["cards"]),read_counter(config["counteroffer"]),
                       read_monopoly(config["monopoly"]))
