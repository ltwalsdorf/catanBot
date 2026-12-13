"""Evaluate local Catan road paths for a settlement or Longest Road finish."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import INCIDENT, settlement_site_open
from planning_snake_cards import SnakeCardBot, policy as older
from planning_cards import read_cards
from planning_snake import read_snake
from planning_v2 import parameters
from resource_tracker import change
from simulator import COSTS, Game, SEATS, available_road_sites, covers, longest_road


@dataclass(frozen=True)
class Finish:
    route: float=0
    race: float=0
    card: float=0
    certainty: float=0
    contest: float=0


def read_finish(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(Finish)}:
        raise ValueError("Invalid road-finish configuration")
    if any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=5 for v in x.values()):
        raise ValueError("Invalid road-finish weights")
    return Finish(**x)


def placed(roads,seat,edge):
    return roads[:edge]+(seat,)+roads[edge+1:]


@lru_cache(maxsize=8192)
def connected_sites(buildings,roads,seat):
    return frozenset(v for v,b in enumerate(buildings)
                     if b is None and settlement_site_open(buildings,v)
                     and any(roads[e]==seat for e in INCIDENT[v]))


@lru_cache(maxsize=4096)
def lengths(buildings,roads):
    return tuple(longest_road(buildings,roads,seat) for seat in SEATS)


class RoadFinishBot(SnakeCardBot):
    def __init__(self,seed,seat,base,snake,cards,finish):
        super().__init__(seed,seat,base,snake,cards)
        self.finish=finish

    def evaluate_path(self,view,roads,hand):
        own=view.seat
        vp=view.scores[own]
        cfg=self.finish
        old=lengths(view.buildings,view.roads)
        new=list(old)
        new[own]=longest_road(view.buildings,roads,own)
        holder=Game.award(new,5,view.road_award)
        swing=2*((holder==own)-(view.road_award==own))
        if cfg.certainty and vp+swing>=10:
            return 180.0
        late=max(.16,(vp-3)/5)
        added=connected_sites(view.buildings,roads,own)-connected_sites(view.buildings,view.roads,own)
        can_build=view.buildings.count((own,1))<5 and covers(hand,COSTS["settlement"])
        secure=bool(added and can_build)
        if secure and cfg.certainty and vp+swing>=9:
            # A settlement on an empty, connected site doesn't break our own road.
            return 150.0
        quality=max((self.site_value(view,v) for v in added),default=0)
        target=max(5,max(old[i] for i in SEATS if i!=own)+1)
        progress=max(0,(1+max(0,target-new[own]))**-1-(1+max(0,target-old[own]))**-1)
        denied=bool(view.road_award not in (None,own) and holder!=view.road_award)
        return (cfg.route*(.16*quality+.65*secure)*(.65+.35*late)
                +cfg.race*(.7*swing*late+progress)
                +cfg.contest*.55*denied*late)

    def road_outcome(self,view,edge,hand,two=False):
        own=view.seat
        one=placed(view.roads,own,edge)
        value=self.evaluate_path(view,one,hand)
        if two and value<175:
            for e in available_road_sites(view.buildings,one,own):
                value=max(value,self.evaluate_path(view,placed(one,own,e),hand))
        return value

    def score(self,view,action,road_lengths=None):
        value=super().score(view,action,road_lengths)
        cfg=self.finish
        if not any((cfg.route,cfg.race,cfg.card,cfg.certainty,cfg.contest)):
            return value
        k=action.kind
        if k=="road" and view.phase in ("main","free_road"):
            if value>=100:
                return value
            free=view.phase=="free_road"
            # The event for the player's own preceding action is public:
            # Road Building itself precedes the first free placement only.
            first=free and any(e.kind=="development" and e.data==(view.seat,"roads") for e in view.events)
            hand=view.hand if free else change(view.hand,give=COSTS["road"])
            score=self.road_outcome(view,action.args[0],hand,first)
            return 1200+score if score>=140 else value+score
        if k=="roads" and cfg.card:
            best=max((self.road_outcome(view,e,view.hand,two=True)
                      for e in available_road_sites(view.buildings,view.roads,view.seat)),default=0)
            if best>=140:
                return 1200+best
            if view.phase=="roll" or (view.scores[view.seat]<8 and best<.35*cfg.card):
                return -.02
            return value+best
        return value


def policy(seed,seat,config):
    if config.get("architecture")!="planning-road-finish-v1":
        return older(seed,seat,config)
    return RoadFinishBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_finish(config["finish"]))
