"""Choose when and where to use a Knight while contesting Largest Army."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot, policy as older_policy, read_monopoly
from planning_snake import read_snake
from planning_v2 import parameters
from simulator import SEATS


@dataclass(frozen=True)
class KnightWindow:
    unblock: float
    pressure: float
    race: float
    preserve: float
    placement: float


def read_knight(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(KnightWindow)}:
        raise ValueError("Invalid Knight timing fields")
    if any(type(y) not in (int,float) or not isfinite(y) or not 0<=y<=6 for y in x.values()):
        raise ValueError("Invalid Knight timing weights")
    return KnightWindow(**x)


@lru_cache(maxsize=4096)
def tile_stats(board,buildings):
    values=[]
    for i,corners in enumerate(TILES):
        levels=[0]*4
        for v in corners:
            if (b:=buildings[v]) is not None:
                levels[b[0]]+=b[1]
        pip=(6-abs(7-board.numbers[i]))/5 if board.numbers[i] else 0.
        values.append((tuple(levels),pip,board.resources[i]))
    return tuple(values)


class KnightWindowBot(MonopolyBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly,knight):
        super().__init__(seed,seat,base,snake,cards,trade,monopoly)
        self.knight=knight
        self.from_knight=False

    def observe(self,view):
        super().observe(view)
        for e in view.events:
            if e.kind=="development" and e.data[0]==view.seat and e.data[1]=="knight":
                self.from_knight=True
            elif e.kind in ("robber","turn"):
                self.from_knight=False

    @staticmethod
    def own_tile(view,levels,pip,resource):
        if resource is None:
            return 0.
        scarce=(1+.17*max(0,2-view.hand[resource]))
        return levels[view.seat]*pip*scarce

    def pressure(self,view,tile,values):
        lvl,pip,res=values[tile]
        s=view.seat
        deny=sum(n*pip*(.16+.12*max(0,view.scores[r]-5))
                 for r,n in enumerate(lvl) if r!=s)
        own=self.own_tile(view,lvl,pip,res)
        return self.knight.pressure*deny-self.knight.unblock*.75*own

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        cfg=self.knight
        if not any((cfg.unblock,cfg.pressure,cfg.race,cfg.preserve,cfg.placement)):
            return base
        if action.kind=="knight" and base<100:
            v=tile_stats(view.board,view.buildings)
            current=view.robber
            levels,pip,resource=v[current]
            recovery=self.own_tile(view,levels,pip,resource)
            # The already-blocked rival benefit is lost once the robber moves.
            best=max(self.pressure(view,i,v) for i in range(len(v)) if i!=current)
            old_denial=self.pressure(view,current,v)+cfg.unblock*.75*recovery
            held=sum(k=="knight" and t<view.turn for k,t in view.development)
            own=view.scores[view.seat]
            rival=max(view.scores[i] for i in SEATS if i!=view.seat)
            army=self.award_progress(view,view.knights_played,view.knights_played[view.seat]+1,3,view.army_award)
            phase=1.18 if view.phase=="roll" else .75
            assert recovery>=0
            impulse=(cfg.unblock*recovery*phase + max(-.7,best-old_denial)
                     +cfg.race*(.35*army+.12*max(0,held-1)) + .12*max(0,rival-7))
            cost=cfg.preserve*(1.18-.12*max(0,own-5)-.10*max(0,held-1))
            if view.phase=="main" and recovery>.1 and not army:
                cost+=.55
            return 8*(impulse-cost)
        if action.kind=="robber" and self.from_knight and cfg.placement:
            tile,victim=action.args
            values=tile_stats(view.board,view.buildings)
            edge=.10 if victim is not None and view.scores[victim]>=7 else 0
            return base+cfg.placement*(self.pressure(view,tile,values)+edge)
        return base


def policy(seed,seat,config):
    if config.get("architecture")!="planning-knight-window-v1":
        return older_policy(seed,seat,config)
    return KnightWindowBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                           read_cards(config["cards"]),read_counter(config["counteroffer"]),
                           read_monopoly(config["monopoly"]),read_knight(config["knight"]))
