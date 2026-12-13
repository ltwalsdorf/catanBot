"""Settlement-pair feature policy for the opening; retain the incumbent in main play."""
from dataclasses import dataclass, fields
from functools import lru_cache

from board import NEIGHBORS, TOUCHES, settlement_site_open
from planning_v2 import LearnedPlanningBot, parameters


@dataclass(frozen=True)
class Opening:
    engine: float = 0.0
    city: float = 0.0
    expansion: float = 0.0
    dice_spread: float = 0.0
    escape: float = 0.0
    launch: float = 0.0


def read_opening(obj):
    if not isinstance(obj,dict) or set(obj)!={f.name for f in fields(Opening)}:
        raise ValueError("Invalid opening weights")
    if any(type(v) not in (int,float) or not 0<=v<=3 for v in obj.values()):
        raise ValueError("Invalid opening values")
    return Opening(**obj)


@lru_cache(maxsize=16384)
def opening_features(board, buildings, seat, site):
    owned=[v for v,b in enumerate(buildings) if b and b[0]==seat]
    vertices=[*owned,site]
    rates=[0]*5
    rolls=[0]*13
    launch=set()
    for v in vertices:
        for tile in TOUCHES[v]:
            number=board.numbers[tile]
            resource=board.resources[tile]
            if resource is None or not number: continue
            pips=6-abs(7-number)
            rates[resource]+=pips
            rolls[number]+=pips
            if v==site: launch.add(resource)
    lumber,brick,wool,grain,ore=rates
    # Bottlenecks matter: sheep cannot substitute for missing ore in an army route.
    development=min(wool,grain,ore)
    city=min(grain/2,ore/3)
    expansion=min(lumber,brick,wool,grain)+0.30*min(lumber,brick)
    spread=-(sum(max(0,pips-5) for pips in rolls))/2
    # Ask how many legal outward sites remain reachable in two or three edges.
    # Other players' occupied intersections cannot be traversed.
    placed=list(buildings)
    placed[site]=(seat,1)
    visited={site}
    front={site}
    exits=0.0
    for depth in range(1,4):
        following={u for v in front for u in NEIGHBORS[v] if placed[u] is None and u not in visited}
        visited.update(following)
        front=following
        if depth>=2:
            exits+=sum(settlement_site_open(placed,u) for u in following)/(depth-1)
    starter=(len(launch)/3+int(0 in launch and 1 in launch)/2+int(3 in launch and 4 in launch)/3) if owned else 0
    return development,city,expansion,spread,min(3,exits)/2,starter


class OpeningPlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,opening):
        super().__init__(seed,seat,base)
        self.opening=opening
        self._opening=tuple(getattr(opening,f.name) for f in fields(Opening))

    def score(self,view,action,road_lengths=None):
        score=super().score(view,action,road_lengths)
        if view.phase=="setup_settlement" and action.kind=="settlement" and any(self._opening):
            features=opening_features(view.board,view.buildings,view.seat,action.args[0])
            score+=sum(w*f for w,f in zip(self._opening,features))
        return score


def policy(seed,seat,config):
    if config.get("architecture")=="planning-opening-v1":
        return OpeningPlanningBot(seed,seat,parameters(config["parameters"]),read_opening(config["opening"]))
    if config.get("architecture")=="planning-v2":
        return LearnedPlanningBot(seed,seat,parameters(config["parameters"]))
    raise ValueError("Unsupported planning architecture")
