"""Train spend/hold decisions around the hand-size penalty on rolling seven."""
from collections import Counter
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot, policy as earlier, read_monopoly, take_count
from planning_snake import read_snake
from planning_v2 import parameters
from simulator import COSTS, bank_rate


@dataclass(frozen=True)
class SevenRisk:
    bank: float
    road: float
    buy: float
    gain: float
    horizon: float


def read_risk(payload):
    if not isinstance(payload, dict) or set(payload) != {f.name for f in fields(SevenRisk)}:
        raise ValueError("Invalid seven-risk fields")
    if any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 5 for v in payload.values()):
        raise ValueError("Invalid seven-risk coefficients")
    if not 1 <= payload["horizon"] <= 4:
        raise ValueError("Invalid seven-risk horizon")
    return SevenRisk(**payload)


@lru_cache(maxsize=2048)
def gain_distribution(board, buildings, robber, bank, seat):
    """Odds of a non-seven producing N cards; use public robber and bank."""
    own = [[0] * 5 for _ in range(13)]
    need = [[0] * 5 for _ in range(13)]
    for i, corners in enumerate(TILES):
        number, resource = board.numbers[i], board.resources[i]
        if i == robber or not number:
            continue
        for vertex in corners:
            b = buildings[vertex]
            if b:
                need[number][resource] += b[1]
                if b[0] == seat:
                    own[number][resource] += b[1]
    histogram = Counter()
    for number in range(2, 13):
        if number != 7:
            histogram[sum(count for r, count in enumerate(own[number])
                          if need[number][r] <= bank[r])] += 6 - abs(7 - number)
    return tuple(sorted(histogram.items()))


@lru_cache(maxsize=32768)
def expected_loss(gain, count, rolls):
    """Expected first-seven discard loss; snapshots bank/robber, not future trades."""
    immediate = count // 2 if count > 7 else 0
    result = immediate / 6
    if rolls > 1:
        result += sum(weight * expected_loss(gain, count + cards, rolls - 1)
                      for cards, weight in gain) / 36
    return result


class SevenRiskBot(MonopolyBot):
    def __init__(self, seed, seat, base, snake, cards, trade, monopoly, seven_risk):
        super().__init__(seed, seat, base, snake, cards, trade, monopoly)
        self.seven_risk = seven_risk

    def score(self, view, action, road_lengths=None):
        base = super().score(view, action, road_lengths)
        k, args = action.kind, action.args
        p = self.seven_risk
        if base >= 100 or view.phase not in ("main", "roll") or view.offer:
            return base
        count = sum(view.hand)
        if k in ("monopoly", "plenty"):
            # After a main-phase play we can normally spend the new cards first.
            if view.phase != "roll" or not p.gain:
                return base
            delta = sum(args) if k == "plenty" else take_count(view, args[0])
            return base - p.gain * (expected_loss((), count + delta, 1) - expected_loss((), count, 1))
        if view.phase != "main" or k not in ("road", "buy", "bank") or count < 5:
            return base
        w = getattr(p, k)
        if not w:
            return base
        spend = (bank_rate(view.board.ports, view.buildings, view.seat, args[0]) - 1
                 if k == "bank" else sum(COSTS[k]))
        dist = gain_distribution(view.board, view.buildings, view.robber, view.bank, view.seat)
        # Horizon is interpolated so the fitter can tune it continuously.
        lower = int(p.horizon)
        t = p.horizon - lower
        change = (1-t) * (expected_loss(dist, count, lower) - expected_loss(dist, count-spend, lower))
        if t:
            change += t * (expected_loss(dist, count, lower+1)-expected_loss(dist, count-spend, lower+1))
        return base + w * change


def policy(seed, seat, config):
    if config.get("architecture") != "planning-seven-risk-v1":
        return earlier(seed, seat, config)
    return SevenRiskBot(seed, seat, parameters(config["parameters"]), read_snake(config["snake"]),
                        read_cards(config["cards"]), read_counter(config["counteroffer"]),
                        read_monopoly(config["monopoly"]), read_risk(config["seven_risk"]))
