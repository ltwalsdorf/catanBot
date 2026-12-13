"""Learn a small, inspectable planning policy from full-game win outcomes."""
from dataclasses import dataclass, fields, replace
from functools import lru_cache

from board import TILES
from simulator import COSTS, SEATS, longest_road
from weighted_bot import PLANNING_WEIGHTS, WeightedBot, build_deficit, build_objectives, change


@dataclass(frozen=True)
class PlanningParameters:
    production: float = 1.3
    diversity: float = 1.2
    city_resources: float = 0.0
    road_value: float = 0.8
    road_reserve: float = 0.60
    buy_value: float = 0.85
    army: float = 0.65
    road_award: float = 0.45
    trade: float = 1.05
    trade_rival: float = 0.35
    robber: float = 0.50


def parameters(source):
    if not isinstance(source, dict) or set(source) != {f.name for f in fields(PlanningParameters)}:
        raise ValueError("Invalid planning policy fields")
    if any(type(x) not in (int, float) or not 0 <= x <= 8 for x in source.values()):
        raise ValueError("Invalid planning policy weights")
    return PlanningParameters(**source)


@lru_cache(maxsize=2048)
def production(board, buildings, robber):
    rates = [[0.0]*5 for _ in SEATS]
    for i, vertices in enumerate(TILES):
        r = board.resources[i]
        if r is None:
            continue
        chance = (6 - abs(7-board.numbers[i]))/36
        if i == robber:
            chance *= 0.4
        for vertex in vertices:
            if buildings[vertex] is not None:
                seat, level = buildings[vertex]
                rates[seat][r] += level*chance
    return tuple(tuple(r) for r in rates)


class LearnedPlanningBot(WeightedBot):
    """The simulator supplies only the acting player's observation."""
    def __init__(self, seed, seat, policy):
        self.policy = policy
        super().__init__(seed, seat, replace(PLANNING_WEIGHTS,
              production=policy.production, diversity=policy.diversity, city_resources=policy.city_resources,
              expansion=policy.road_value, development=policy.buy_value, trading=policy.trade,
              robber_hand=policy.robber, road_race=policy.road_award, army_race=policy.army))

    def exchange_value(self, view, rival, give, take):
        value = super().exchange_value(view, rival, give, take)
        if rival is not None:
            # Penalize near-leaders receiving scarce build resources, using only
            # public production and the visible payment, not their actual hand.
            rates = production(view.board, view.buildings, view.robber)[rival]
            score = view.scores[rival]
            shortage = sum(n*max(0.0, 0.22-rates[r]) for r,n in enumerate(give))
            value -= self.policy.trade_rival*shortage*max(0.0,(score-4)/5)
        return value

    def score(self, view, action, road_lengths=None):
        k = action.kind
        if k not in ("road","buy","knight","robber","city","settlement"):
            return super().score(view, action, road_lengths)
        own = view.scores[view.seat]
        if own >= 9 and k in ("city","settlement"):
            return 1000 + self.site_value(view,action.args[0])
        p = self.policy
        if k == "road" and view.phase == "main":
            edge, = action.args
            opening = self.expansion_value(view,edge)
            if road_lengths is None and own >= 8 and view.road_award != view.seat:
                road_lengths = tuple(longest_road(view.buildings, view.roads, seat) for seat in SEATS)
            award = self.road_race_bonus(view, edge, road_lengths) if road_lengths is not None else 0.0
            if award >= 100:
                return 1000
            own_hand = view.hand
            after = change(own_hand, give=COSTS["road"])
            lost_progress = sum(max(0, build_deficit(after,COSTS[kind]) -
                                    build_deficit(own_hand,COSTS[kind])) *
                                (1/(1+build_deficit(own_hand,COSTS[kind])))
                                for kind,value in build_objectives(view)
                                if kind in ("city","settlement") and value >= 4)
            late = 1.0+0.12*max(0,own-5)
            return p.road_value*opening - 0.65 - p.road_reserve*lost_progress + p.road_award*award*late
        if k == "buy":
            rates = production(view.board,view.buildings,view.robber)
            def pace(seat):
                return min(rates[seat][r] for r in (2,3,4))
            rival=max((pace(s) for s in SEATS if s!=view.seat),default=0)
            lead=max(-0.20,min(0.20,pace(view.seat)-rival))
            if own == 9:
                lead += 0.17
            return p.buy_value + p.army*(self.knight_purchase_bonus(view)+2.8*lead)
        if k == "knight":
            progress=self.award_progress(view,view.knights_played,view.knights_played[view.seat]+1,3,view.army_award)
            return 1000 if progress>=100 else 18+p.army*progress
        if k == "robber":
            tile, victim = action.args
            base=super().score(view,action,road_lengths)
            # Stronger blocking on high-production tiles and on higher-scoring rivals.
            pips=(6-abs(7-view.board.numbers[tile])) if view.board.numbers[tile] else 0
            denied=sum(level*(view.scores[seat]/6+0.3 if seat!=view.seat else -2)
                       for vertex in TILES[tile] if (b:=view.buildings[vertex])
                       for seat,level in [b])
            return base+p.robber*pips*denied/5
        return super().score(view,action,road_lengths)
