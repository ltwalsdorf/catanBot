"""Train development-card timing from public board state and private own hand."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_v2 import LearnedPlanningBot, parameters
from resource_tracker import change
from simulator import COSTS, SEATS
from weighted_bot import build_deficit, position_build_objectives


@dataclass(frozen=True)
class Cards:
    monopoly: float = 0
    plenty: float = 0
    knight: float = 0


def read_cards(data):
    if not isinstance(data,dict) or set(data)!={f.name for f in fields(Cards)}:
        raise ValueError("Invalid development-card parameters")
    if any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=4 for v in data.values()):
        raise ValueError("Invalid development-card weights")
    return Cards(**data)


def objectives(view,seat):
    return tuple((k,v) for k,v in position_build_objectives(view.buildings,view.roads,seat)
                 if (k!="buy" or view.development_remaining) and k!="road"
                 and (k!="settlement" or v>=4))


def progress_gain(before,after,options):
    return max((v*((1+build_deficit(after,COSTS[k]))**-2-(1+build_deficit(before,COSTS[k]))**-2)
                for k,v in options),default=0)


@lru_cache(maxsize=4096)
def knight_window(board,buildings,scores,robber,seat):
    # Moving a robber reopens the old tile; count this cost as well as the new target.
    def value(t):
        number=board.numbers[t]
        if not number: return 0
        pips=6-abs(7-number)
        return pips/5*sum(level*(-2 if owner==seat else .40+.18*max(0,scores[owner]-3))
                          for v in TILES[t] if (b:=buildings[v]) for owner,level in (b,))
    return max(value(t) for t in range(len(TILES)) if t!=robber)-value(robber)


class CardPlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,cards):
        super().__init__(seed,seat,base)
        self.cards=cards
        self._counts={}

    def observe(self,view):
        super().observe(view)
        self._counts.clear()

    def score(self,view,action,road_lengths=None):
        value=super().score(view,action,road_lengths)
        k=action.kind
        cfg=self.cards
        own=view.scores[view.seat]
        if k=="knight" and cfg.knight and value<100:
            held=sum(c=="knight" and t<view.turn for c,t in view.development)
            gain=knight_window(view.board,view.buildings,view.scores,view.robber,view.seat)
            progress=self.award_progress(view,view.knights_played,view.knights_played[view.seat]+1,3,view.army_award)
            target=1.5+cfg.knight
            if gain+.7*progress+.35*(held-1)+.40*max(0,own-6)<target:
                return -.02
        if k=="monopoly" and cfg.monopoly:
            r,=action.args
            take=19-view.bank[r]-view.hand[r]
            after=change(view.hand,take=tuple(take if j==r else 0 for j in range(len(view.hand))))
            choices=objectives(view,view.seat)
            effect=progress_gain(view.hand,after,choices)
            if own>=9 and any(k in ("city","settlement") and build_deficit(view.hand,COSTS[k])>0
                              and not build_deficit(after,COSTS[k]) for k,v in choices):
                return 900
            denial=sum(max(0,view.scores[s]-6)*self._expected(s)[r]/5
                       for s in SEATS if s!=view.seat and view.scores[s]>=7)
            value+=cfg.monopoly*(effect+denial-.60*max(0,3-take)-.4*(view.phase=="roll"))
        if k=="plenty" and cfg.plenty:
            after=change(view.hand,take=action.args)
            choices=objectives(view,view.seat)
            effect=progress_gain(view.hand,after,choices)
            if own>=9 and any(k in ("city","settlement") and build_deficit(view.hand,COSTS[k])>0
                              and not build_deficit(after,COSTS[k]) for k,v in choices):
                return 900
            # Delay until dice are known unless this would complete the win.
            if view.phase=="roll":
                return -.02
            # A late, poor draw is less valuable than saving this scarce card.
            if effect<.10*cfg.plenty and own<8:
                return -.02
            value+=cfg.plenty*effect
        return value

    def _expected(self,seat):
        if seat not in self._counts:
            self._counts[seat]=self.tracker.expected_counts(seat) if self.tracker else (0,)*5
        return self._counts[seat]


def policy(seed,seat,config):
    if config.get("architecture")=="planning-cards-v1":
        return CardPlanningBot(seed,seat,parameters(config["parameters"]),read_cards(config["cards"]))
    if config.get("architecture")=="planning-v2":
        return LearnedPlanningBot(seed,seat,parameters(config["parameters"]))
    raise ValueError("Unsupported planning architecture")
