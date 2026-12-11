"""Search deterministic bank/port exchanges and Year of Plenty to fund a build."""
from dataclasses import dataclass, fields
from math import isfinite

from planning_cards import read_cards
from planning_snake import read_snake
from planning_snake_cards import SnakeCardBot, policy as older_policy
from planning_v2 import parameters
from simulator import Action, COSTS, bank_rate
from weighted_bot import position_build_objectives


@dataclass(frozen=True)
class Conversion:
    min_vp: int
    max_swaps: int
    max_spend: float
    plenty_cost: float


def read_conversion(data):
    if not isinstance(data, dict) or set(data) != {f.name for f in fields(Conversion)}:
        raise ValueError("Invalid conversion fields")
    if (type(data["min_vp"]) != int or not 2 <= data["min_vp"] <= 9
            or type(data["max_swaps"]) != int or not 1 <= data["max_swaps"] <= 2
            or any(type(data[k]) not in (int, float) or not isfinite(data[k])
                   or not 0 <= data[k] <= 10 for k in ("max_spend", "plenty_cost"))):
        raise ValueError("Invalid conversion parameter")
    return Conversion(**data)


def finish_paths(hand, stock, rates, cost, swaps, plenty, cap):
    """Return the cheapest first action for exactly funding one board-legal build.

    Swaps only fill current deficits while preserving the target cost. A playable
    Plenty may precede or follow a swap. Changes to public bank stock propagate.
    """
    options = []

    def visit(cards, bank, left, card, route, spend):
        deficit = tuple(max(0, want-have) for want, have in zip(cost, cards))
        missing = sum(deficit)
        if not missing:
            if route:
                options.append((spend, len(route), route))
            return
        if missing > left+2*card or spend > cap:
            return
        if left:
            for take, need in enumerate(deficit):
                if not need or not bank[take]:
                    continue
                for give, (have, want, rate) in enumerate(zip(cards, cost, rates)):
                    if have-want < rate:
                        continue
                    nxt, pool = list(cards), list(bank)
                    nxt[give]-=rate
                    nxt[take]+=1
                    pool[give]+=rate
                    pool[take]-=1
                    visit(nxt, pool, left-1, card, route+(Action("bank",(give,take)),), spend+rate-1)
        if card and sum(bank):
            count=min(2,sum(bank))
            for a in range(5):
                for b in (range(a,5) if count==2 else (None,)):
                    draw=tuple(int(j==a)+int(j==b) for j in range(5))
                    if not any(d and n for d,n in zip(draw,deficit)) or any(d>n for d,n in zip(draw,bank)):
                        continue
                    visit([x+d for x,d in zip(cards,draw)],[x-d for x,d in zip(bank,draw)],
                          left,False,route+(Action("plenty",draw),),spend)
    visit(hand, stock, swaps, plenty, (), 0)
    return options


class ConversionBot(SnakeCardBot):
    def __init__(self, seed, seat, base, snake, cards, conversion):
        super().__init__(seed, seat, base, snake, cards)
        self.conversion=conversion

    def choose(self, view):
        cfg=self.conversion
        own=view.scores[view.seat]
        if view.phase!="main" or view.offer or own<cfg.min_vp:
            return super().choose(view)
        kinds={a.kind for a in view.actions}
        if kinds.intersection(("city","settlement")):
            return super().choose(view)
        if not kinds.intersection(("bank","plenty")):
            return super().choose(view)
        rates=tuple(bank_rate(view.board.ports,view.buildings,view.seat,r) for r in range(5))
        cap=10 if own>=9 else cfg.max_spend
        options=[]
        for k,value in position_build_objectives(view.buildings,view.roads,view.seat):
            if k not in ("city","settlement") or value<4:
                continue
            for spend,count,route in finish_paths(view.hand,view.bank,rates,COSTS[k],cfg.max_swaps,"plenty" in kinds,cap):
                price=spend+cfg.plenty_cost*any(a.kind=="plenty" for a in route)
                if route[0] in view.actions and (own>=9 or price<=cap):
                    options.append((price,count,-value,route[0]))
        if not options:
            return super().choose(view)
        best=min(options,key=lambda t:t[:3])[3]
        if own>=9:
            return best
        previous=self.last_offer
        normal=super().choose(view)
        # Preserve awarded routes and reliable development effects. A completed
        # build plan can displace buying and holding or exchanging for later use.
        if normal.kind in ("end","bank","offer","plenty","buy"):
            self.last_offer=previous
            return best
        return normal


def policy(seed, seat, config):
    if config.get("architecture")!="planning-conversion-v1":
        return older_policy(seed,seat,config)
    return ConversionBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_conversion(config["conversion"]))
