"""Choose free starting roads by estimating the chances of a third settlement."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import NEIGHBORS, TOUCHES, road_expansion_sites
from planning_cards import read_cards
from planning_snake import board_features, legal_mask, project, read_snake
from planning_snake_cards import SnakeCardBot, policy as older_policy
from planning_v2 import parameters
from simulator import SETUP, COSTS


@dataclass(frozen=True)
class LaunchRoad:
    forecast: float
    bottleneck: float
    port: float
    contest: float
    optionality: float
    floor: float


def read_launch(data):
    if not isinstance(data,dict) or set(data)!={f.name for f in fields(LaunchRoad)}:
        raise ValueError("Invalid launch-road fields")
    if any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=5 for x in data.values()):
        raise ValueError("Invalid launch-road weights")
    return LaunchRoad(**data)


NEAR=tuple(frozenset({i,*ns,*(q for n in ns for q in NEIGHBORS[n])})
           for i,ns in enumerate(NEIGHBORS))


@lru_cache(maxsize=4096)
def forecast_board(board, buildings, seat):
    total=sum(b is not None for b in buildings)
    sequence=SETUP[total:]
    owners=tuple(next((i for i,b in enumerate(buildings) if b and b[0]==p),None) for p in range(4))
    features=board_features(board)
    mask=legal_mask(buildings)
    scenarios=[]
    for style in (range(3) if sequence else (0,)):
        future=list(buildings)
        _, placements=project(features,mask,owners,sequence,style)
        for owner, site in placements:
            future[site]=(owner,1)
        # The most recent own projected placement receives bank cards, not both.
        own_last=next((s for p,s in reversed(placements) if p==seat),None)
        launch=(tuple(sum(board.resources[t]==r for t in TOUCHES[own_last]) for r in range(5))
                if own_last is not None else None)
        scenarios.append((tuple(future),launch))
    return tuple(scenarios)


def road_profile(features, buildings, roads, seat, edge, hand, p):
    assets=[x for i,x in enumerate(features) if buildings[i] and buildings[i][0]==seat]
    supply=tuple(sum(a[0][r] for a in assets) for r in range(5))
    existing_ports={port for a in assets for port in a[2]}
    options=[]
    for site,distance in road_expansion_sites(buildings,roads,seat,edge):
        if distance>2:
            continue
        pip,_,ports=features[site]
        # Both building and getting there consume resources. Launch cards and
        # expected production influence whether the closer route is affordable.
        need=[max(0,COSTS["settlement"][r]+distance*COSTS["road"][r]-hand[r]) for r in range(5)]
        wait=max((36*n/(x+2) for n,x in zip(need,supply)),default=0)
        diversity=sum(q/(2+x) for q,x in zip(pip,supply))
        new_ports=set(ports)-existing_ports
        barter=max((sum(supply)/24 if k is None else (supply[k]+pip[k])/7 for k in new_ports),default=0)
        rivals=sum(bool(buildings[q] and buildings[q][0]!=seat) for q in NEAR[site])
        value=(.36*sum(pip)+p.bottleneck*diversity+p.port*barter)/(1+.57*distance+.027*wait)
        options.append(max(0,value-p.contest*.24*rivals))
    options.sort(reverse=True)
    return (options[0]+p.optionality*.35*options[1] if len(options)>1
            else options[0] if options else 0)


class LaunchRoadBot(SnakeCardBot):
    def __init__(self,seed,seat,base,snake,cards,launch):
        super().__init__(seed,seat,base,snake,cards)
        self.launch=launch

    def choose(self,view):
        p=self.launch
        if view.phase!="setup_road" or not p.forecast or len(view.actions)<2:
            return super().choose(view)
        futures=forecast_board(view.board,view.buildings,view.seat)
        features=board_features(view.board)
        # Reject invalid model attempts by restricting output to simulator actions.
        choices=[]
        for a in view.actions:
            edge,=a.args
            scores=[road_profile(features,b,view.roads,view.seat,edge,launch or view.hand,p)
                    for b,launch in futures]
            robust=(sum(scores)/len(scores)+p.floor*min(scores))/(1+p.floor)
            choices.append((self.score(view,a)+p.forecast*robust+.001*self.rng.random(),a))
        return max(choices,key=lambda x:x[0])[1]


def policy(seed,seat,config):
    if config.get("architecture")!="planning-launch-road-v1":
        return older_policy(seed,seat,config)
    return LaunchRoadBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_launch(config["launch"]))
