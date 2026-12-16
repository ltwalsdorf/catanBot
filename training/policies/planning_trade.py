"""Fit marginal trade value from production and observation-only rival beliefs."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from planning_v2 import LearnedPlanningBot, parameters, production
from resource_tracker import change
from simulator import COSTS, covers
from weighted_bot import build_deficit, position_build_objectives


@dataclass(frozen=True)
class Trade:
    tempo: float = 0
    protection: float = 0
    reserve: float = 0


def read_trade(data):
    if not isinstance(data,dict) or set(data)!={f.name for f in fields(Trade)}:
        raise ValueError("Invalid trade fields")
    if any(type(v) not in (float,int) or not isfinite(v) or not 0<=v<=8 for v in data.values()):
        raise ValueError("Invalid trade weights")
    return Trade(**data)


def priorities(view, seat):
    return tuple((k,v) for k,v in position_build_objectives(view.buildings,view.roads,seat)
                 if (k != "buy" or view.development_remaining)
                 and (k not in ("city","settlement") or v>=4))


def horizon(hand, cost, rates):
    waits=[max(0,n-h)/(r+.07) for n,h,r in zip(cost,hand,rates)]
    return max(waits)+.25*sum(waits)


def potential(hand,rates,objectives):
    return max((value/(1+.32*horizon(hand,COSTS[k],rates)) for k,value in objectives),default=0)


def reserve_gain(before,after,rates):
    # Preserve diversity in cards with weak production, but only up to two copies.
    return sum((min(2,a)-min(2,b))*max(0,.24-r) for b,a,r in zip(before,after,rates))


@lru_cache(maxsize=8192)
def rival_delta(hand,give,take,objectives):
    after=change(hand,take,give)
    return max((value*(1/(1+build_deficit(after,COSTS[k]))**2
                      -1/(1+build_deficit(hand,COSTS[k]))**2)
                for k,value in objectives if k!="road"),default=0)


class TradePlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,trade):
        super().__init__(seed,seat,base)
        self.trade=trade
        self._belief={}

    def observe(self,view):
        super().observe(view)
        self._belief.clear()

    def exchange_value(self,view,rival,give,take):
        value=super().exchange_value(view,rival,give,take)
        p=self.trade
        if not any((p.tempo,p.reserve,p.protection)):
            return value
        after=change(view.hand,give,take)
        rates=production(view.board,view.buildings,view.robber)[view.seat]
        if p.tempo:
            objectives=priorities(view,view.seat)
            value+=p.tempo*(potential(after,rates,objectives)-potential(view.hand,rates,objectives))
        if p.reserve:
            value+=p.reserve*reserve_gain(view.hand,after,rates)
        if rival is not None and p.protection and self.tracker and view.scores[rival]>=5:
            objectives=priorities(view,rival)
            if rival not in self._belief:
                self._belief[rival]=self.tracker.hand_probabilities(rival)
            weighted=mass=0.0
            for hand,prob in self._belief[rival].items():
                if covers(hand,take):
                    weighted+=prob*max(0,rival_delta(hand,give,take,objectives))
                    mass+=prob
            if mass:
                # Condition on eligibility, not on a private hand or hidden score.
                threat=min(1,(view.scores[rival]-4)/5)
                value-=p.protection*threat*threat*weighted/mass
        return value


def policy(seed,seat,config):
    if config.get("architecture")=="planning-trade-v1":
        return TradePlanningBot(seed,seat,parameters(config["parameters"]),read_trade(config["trade"]))
    if config.get("architecture")=="planning-v2":
        return LearnedPlanningBot(seed,seat,parameters(config["parameters"]))
    raise ValueError("Unsupported planning architecture")
