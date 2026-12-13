"""Estimate closing threats from public development-card history."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import comb, isfinite

from board import TILES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot, policy as earlier, read_monopoly
from planning_snake import read_snake
from planning_v2 import parameters
from simulator import DECK, SEATS

POINTS = DECK.count("point")


@dataclass(frozen=True)
class HiddenPoints:
    block: float
    steal: float
    trade: float
    race: float
    age: float


def read_hidden(payload):
    if not isinstance(payload,dict) or set(payload)!={f.name for f in fields(HiddenPoints)}:
        raise ValueError("Invalid hidden-points fields")
    if any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=5 for x in payload.values()):
        raise ValueError("Invalid hidden-points weights")
    return HiddenPoints(**payload)


@lru_cache(maxsize=8192)
def point_probability(needed, points, pool, ages, age_weight):
    """Tail of a finite deck distribution tilted toward long-held cards."""
    if needed<=0:
        return 1.
    n=len(ages)
    points=min(points,pool)
    if needed>min(points,n) or n>pool:
        return 0.
    # Coefficient for choosing k point slots among the weighted opponent hand.
    choices=[1.]+[0.]*points
    for turns in ages:
        weight=1+age_weight*min(turns,6)/6
        for k in range(points,0,-1):
            choices[k]+=choices[k-1]*weight
    mass=[w*comb(pool-n,points-k) if 0<=points-k<=pool-n else 0.
          for k,w in enumerate(choices)]
    return sum(mass[needed:])/sum(mass)


class HiddenPointBot(MonopolyBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly,hidden):
        super().__init__(seed,seat,base,snake,cards,trade,monopoly)
        self.hidden=hidden
        self._clock=0
        self._buys=[[] for _ in SEATS]
        self._threat_key=None
        self._threat=(0.,)*4

    def observe(self,view):
        super().observe(view)
        for e in view.events:
            if e.kind=="turn":
                self._clock+=1
            elif e.kind=="buy":
                self._buys[e.data[0]].append(self._clock)
            elif e.kind=="development":
                bought=self._buys[e.data[0]]
                if bought and bought[0]<self._clock:
                    bought.pop(0)

    def hidden_threat(self,view):
        # Buy/play events are public. The only card identities read are our own.
        own_points=sum(card=="point" for card,_ in view.development)
        key=(view.scores,view.development_sizes,view.development_remaining,own_points,self._clock)
        if key!=self._threat_key:
            pool=view.development_remaining+sum(view.development_sizes)-len(view.development)
            points=max(0,POINTS-own_points)
            values=[]
            for i,n in enumerate(view.development_sizes):
                visible=view.scores[i]
                if i==view.seat or visible>=9 or not n or visible+n<9:
                    values.append(0.)
                    continue
                buys=self._buys[i]
                ages=tuple(sorted(min(6,max(0,(self._clock-t)//4)) for t in buys)) if len(buys)==n else (0,)*n
                values.append(point_probability(9-visible,points,pool,ages,self.hidden.age))
            self._threat=tuple(values)
            self._threat_key=key
        return self._threat

    def rival_terms(self,view,rival,give,take,*,known=False):
        chance,risk=super().rival_terms(view,rival,give,take,known=known)
        if self.hidden.trade and view.scores[rival] in (7,8) and risk:
            q=self.hidden_threat(view)[rival]
            base=.55 if view.scores[rival]==8 else .18
            risk*=1+self.hidden.trade*q*(1.4/base-1)
        return chance,risk

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        p=self.hidden
        if base>=100:
            return base
        if action.kind=="robber" and (p.block or p.steal):
            threats=self.hidden_threat(view)
            if not any(threats):
                return base
            tile,victim=action.args
            pips=6-abs(7-view.board.numbers[tile]) if view.board.numbers[tile] else 0
            denial=sum(level*threats[owner] for i in TILES[tile]
                       if (b:=view.buildings[i]) for owner,level in (b,))
            return base+p.block*.30*pips*denial+(p.steal*threats[victim] if victim is not None else 0.)
        if action.kind=="buy" and p.race and view.scores[view.seat]>=7:
            return base+p.race*.65*max(self.hidden_threat(view))
        return base


def policy(seed,seat,config):
    if config.get("architecture")!="planning-hidden-points-v1":
        return earlier(seed,seat,config)
    return HiddenPointBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                          read_cards(config["cards"]),read_counter(config["counteroffer"]),
                          read_monopoly(config["monopoly"]),read_hidden(config["hidden_points"]))
