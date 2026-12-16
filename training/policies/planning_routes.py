"""Select practical victory routes by board access and resource acquisition time."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import INCIDENT, TOUCHES, road_expansion_sites, settlement_site_open
from planning_v2 import LearnedPlanningBot, parameters, production
from resource_tracker import change
from simulator import COSTS, available_road_sites, bank_rate
from weighted_bot import build_deficit


@dataclass(frozen=True)
class Routes:
    expansion: float = 0
    city: float = 0
    army: float = 0
    preserve: float = 0
    commit: float = 0


def read_routes(data):
    if not isinstance(data,dict) or set(data)!={f.name for f in fields(Routes)}:
        raise ValueError("Invalid victory-route fields")
    if any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=5 for v in data.values()):
        raise ValueError("Invalid victory-route weights")
    return Routes(**data)


@lru_cache(maxsize=4096)
def spatial_options(board,buildings,roads,seat):
    can_settle=buildings.count((seat,1))<5
    path=[]
    def site_quality(v):
        return sum(6-abs(7-board.numbers[t]) for t in TOUCHES[v] if board.numbers[t])/11
    if can_settle:
        for v in range(len(buildings)):
            if settlement_site_open(buildings,v) and any(roads[e]==seat for e in INCIDENT[v]):
                path.append((None,0,site_quality(v)))
        remaining=15-roads.count(seat)
        if remaining:
            for e in available_road_sites(buildings,roads,seat):
                for v,d in road_expansion_sites(buildings,roads,seat,e):
                    if d<=1 and d+1<=remaining:
                        path.append((e,d+1,site_quality(v)))
    cities=[site_quality(v) for v,b in enumerate(buildings) if b==(seat,1)] if buildings.count((seat,2))<4 else []
    return tuple(path),max(cities,default=0)


def expected_time(hand,cost,rates,ports):
    surplus=[max(0,h-c) for h,c in zip(hand,cost)]
    spare=sum(s//rate for s,rate in zip(surplus,ports))
    missing=[(max(0,c-h),r) for h,c,r in zip(hand,cost,rates)]
    # Existing spare cards can fill bottlenecks before waiting for future rolls.
    missing.sort(key=lambda x:x[0]/(x[1]+.09),reverse=True)
    waits=[]
    for d,r in missing:
        paid=min(spare,d)
        spare-=paid
        waits.append((d-paid)/(r+.09))
    return max(waits)+.24*sum(waits)


class RoutePlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,routes):
        super().__init__(seed,seat,base)
        self.routes=routes
        self._cached_turn=None
        self._features=None

    def plans(self,view):
        key=(view.board,view.hand,view.buildings,view.roads,view.robber,view.scores,view.knights_played,view.army_award,view.development,view.development_remaining)
        if key==self._cached_turn:
            return self._features
        p=self.routes
        own=view.scores[view.seat]
        rivals=max(s for i,s in enumerate(view.scores) if i!=view.seat)
        phase=max(0.,min(1.,(max(own,rivals)-4)/5))
        rates=production(view.board,view.buildings,view.robber)[view.seat]
        ports=tuple(bank_rate(view.board.ports,view.buildings,view.seat,r) for r in range(5))
        paths,city=spatial_options(view.board,view.buildings,view.roads,view.seat)
        army=0
        if view.development_remaining:
            army=(.7+.55*phase+self.knight_purchase_bonus(view)*.42)*(1+.7*p.army)
        entries=[]
        for edge,roads,quality in paths:
            cost=tuple(s+roads*r for s,r in zip(COSTS["settlement"],COSTS["road"]))
            utility=(.95+(1-phase)*quality)*(1+.65*p.expansion)
            entries.append(("settlement",edge,cost,utility))
        if city:
            entries.append(("city",None,COSTS["city"],(.95+(1-phase)*city*1.05)*(1+.65*p.city)))
        if army:
            entries.append(("buy",None,COSTS["buy"],army))
        def value(hand,entry):
            return entry[3]/(1+.34*expected_time(hand,entry[2],rates,ports))
        front={}
        for entry in entries:
            k,e,*_=entry
            rank=value(view.hand,entry)
            if (k,e) not in front or rank>front[k,e][0]:
                front[k,e]=(rank,entry)
        self._cached_turn=key
        self._features=(front,value)
        return self._features

    def score(self,view,action,road_lengths=None):
        result=super().score(view,action,road_lengths)
        p=self.routes
        if view.phase!="main" or action.kind not in ("road","buy") or result>=100:
            return result
        if not any((p.expansion,p.city,p.army,p.preserve,p.commit)):
            return result
        routes,value=self.plans(view)
        best=max((v[0] for v in routes.values()),default=0)
        if action.kind=="road":
            match=routes.get(("settlement",action.args[0]))
            return result+p.commit*(match[0]-best if match else -.65*best)
        match=routes.get(("buy",None))
        if match is None:
            return result
        after=change(view.hand,give=COSTS["buy"])
        lost=[]
        for (kind,edge),(v,entry) in routes.items():
            if kind!="buy":
                lost.append((max(0,v-value(after,entry)),v))
        protection=max((loss*min(1,v/max(best,.01)) for loss,v in lost),default=0)
        return result+p.commit*(match[0]-best)-p.preserve*protection


def policy(seed,seat,config):
    arch=config.get("architecture")
    base=parameters(config["parameters"])
    if arch=="planning-routes-v1":
        return RoutePlanningBot(seed,seat,base,read_routes(config["routes"]))
    if arch=="planning-v2":
        return LearnedPlanningBot(seed,seat,base)
    raise ValueError("Unsupported planning architecture")
