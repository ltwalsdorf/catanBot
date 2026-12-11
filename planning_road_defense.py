"""Learn when settlements should interrupt a rival's scoring roads."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import INCIDENT, road_expansion_sites
from planning_cards import read_cards
from planning_snake import read_snake
from planning_counteroffer import CounterofferBot, policy as older_policy, read_counter
from planning_v2 import parameters, production
from simulator import COSTS, Game, SEATS, longest_road
from weighted_bot import build_deficit


@dataclass(frozen=True)
class RoadDefense:
    denial: float
    race: float
    setup: float
    territory: float
    readiness: float


def read_defense(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(RoadDefense)}:
        raise ValueError("Invalid road-defense fields")
    if any(type(y) not in (int,float) or not isfinite(y) or not 0<=y<=6 for y in x.values()):
        raise ValueError("Invalid road-defense weights")
    return RoadDefense(**x)


@lru_cache(maxsize=4096)
def counts(buildings,roads):
    return tuple(longest_road(buildings,roads,r) for r in SEATS)


@lru_cache(maxsize=8192)
def cut(buildings,roads,seat,vertex,lengths):
    here=[roads[e] for e in INCIDENT[vertex]]
    rivals=tuple(r for r in SEATS if r!=seat and here.count(r)>=2)
    if not rivals:
        return lengths
    after=list(buildings)
    after[vertex]=(seat,1)
    return tuple(longest_road(after,roads,r) if r in rivals else lengths[r] for r in SEATS)


class RoadDefenseBot(CounterofferBot):
    def __init__(self,seed,seat,base,snake,cards,trade,defense):
        super().__init__(seed,seat,base,snake,cards,trade)
        self.defense=defense

    def blockade(self,view,vertex,lengths,roads=None):
        p=self.defense
        s=view.seat
        roads=view.roads if roads is None else roads
        next_counts=cut(view.buildings,roads,s,vertex,lengths)
        incumbent=view.road_award
        future=Game.award(next_counts,5,incumbent)
        if incumbent is None and future is None:
            points=0.
        elif incumbent==future:
            points=0.
        else:
            def threat(seat):
                return 0. if seat is None else (1.25 if seat==s else .45+.20*max(0,view.scores[seat]-4))
            points=threat(incumbent) - threat(future)
            if future==s:
                points+=2.8
        denial=0.
        reach=0.
        for r in SEATS:
            if r==s:
                continue
            score=view.scores[r]
            reach=max(reach,(.40+.25*max(0,score-5)) if any(roads[e]==r for e in INCIDENT[vertex]) else 0.)
            if lengths[r]>=4 and lengths[r]>next_counts[r]:
                denial+=min(4,lengths[r]-next_counts[r])*(.22+.20*max(0,score-5))
        win=future==s and incumbent!=s and view.scores[s]>=7
        return p.denial*points+p.race*denial+p.territory*.6*reach,win

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        p=self.defense
        mode=view.phase
        k=action.kind
        if k not in ("road","settlement") or base>=100 or mode not in ("main","free_road") or not any((p.denial,p.race,p.setup,p.territory)):
            return base
        s=view.seat
        if k=="settlement" and mode=="main":
            v,=action.args
            if not any(view.roads[e] is not None and view.roads[e]!=s for e in INCIDENT[v]):
                return base
            lengths=road_lengths or counts(view.buildings,view.roads)
            addition,win=self.blockade(view,v,lengths)
            return 1100+base if win else base+addition
        if k=="road" and p.setup and view.buildings.count((s,1))<5 and max(view.scores)>=6:
            edge,=action.args
            sites=[v for v,d in road_expansion_sites(view.buildings,view.roads,s,edge)
                   if d==0 and any(view.roads[e] is not None and view.roads[e]!=s for e in INCIDENT[v])]
            if not sites:
                return base
            after=tuple(n-c for n,c in zip(view.hand,COSTS["road"])) if mode=="main" else view.hand
            distance=build_deficit(after,COSTS["settlement"])
            if distance>2 or (distance and any(a.kind=="settlement" for a in view.actions)):
                return base
            prospective=list(view.roads)
            prospective[edge]=s
            prospective=tuple(prospective)
            lengths=counts(view.buildings,prospective)
            income=production(view.board,view.buildings,view.robber)[s]
            wait=max((max(0,k-n)/(.08+r) for n,k,r in zip(after,COSTS["settlement"],income)),default=0)
            paths=[self.blockade(view,v,lengths,prospective) for v in sites]
            if distance==0 and any(win for _,win in paths):
                return 1080+base
            boost=max(0.,max(val for val,_ in paths))
            return base+p.setup*boost/(1+distance+.15*p.readiness*wait)
        return base


def policy(seed,seat,config):
    if config.get("architecture")!="planning-road-defense-v1":
        return older_policy(seed,seat,config)
    return RoadDefenseBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_counter(config["counteroffer"]),
                         read_defense(config["defense"]))
