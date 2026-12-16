"""Compare legal bank swaps using actual shared dice payout bundles, not mean cards."""
from collections import Counter
from functools import lru_cache
from math import isfinite
from board import TILES
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS, bank_rate, covers
from weighted_bot import position_build_objectives, build_deficit

ARCH = "planning-trade-roll-bundle-v1"
MODES = ("joint", "mean")


@lru_cache(maxsize=4096)
def claims(board, buildings, robber):
    rows = [[[0] * 5 for _ in range(4)] for _ in range(13)]
    for tile, n in enumerate(board.numbers):
        if not n or tile == robber:
            continue
        resource = board.resources[tile]
        for v in TILES[tile]:
            if (b := buildings[v]) is not None:
                s, level = b
                rows[n][s][resource] += level
    return tuple(tuple(tuple(hand) for hand in row) for row in rows)


def payouts(claims_by_roll, bank, seat):
    out = Counter()
    for n in range(2, 13):
        row = claims_by_roll[n]
        hand = []
        for r, stock in enumerate(bank):
            own = row[seat][r]
            total = sum(h[r] for h in row)
            hand.append(own if total <= stock else min(own, stock) if total == own else 0)
        out[tuple(hand)] += 6 - abs(7 - n)
    return tuple(out.items())


def progress(hand, goals):
    values = [w / (1. + build_deficit(hand, COSTS[k])) ** 2 for k, w in goals]
    return max(values, default=0.) + .12 * sum(values)


def value(hand, rolls, goals, *, mode):
    if mode == "mean":
        income = tuple(sum(h[i] * p for h, p in rolls) / 36. for i in range(5))
        return progress(tuple(a + b for a, b in zip(hand, income)), goals)
    return sum(p * progress(tuple(a + b for a, b in zip(hand, h)), goals)
               for h, p in rolls) / 36.


def after_swap(v, a, rates):
    give, take = a.args
    e = tuple((i == take) - rates[give] * (i == give) for i in range(5))
    return tuple(a+b for a,b in zip(v.hand,e)), tuple(a-b for a,b in zip(v.bank,e))


def options(bot, v, anchor, *, locked, mode):
    if type(locked) is not bool or mode not in MODES:
        raise ValueError("Invalid lock or dice model")
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase != "main"
            or v.offer is not None or anchor.kind != "bank" or v.scores[v.seat] >= 9):
        return ()
    pool = [a for a in v.actions if a.kind == "bank" and a != anchor]
    if not pool:
        return ()
    base = bot.score(v, anchor)
    if base >= 100:
        return ()
    goals = tuple((k,w) for k,w in position_build_objectives(v.buildings, v.roads, v.seat)
                  if (k != "settlement" or w >= 4) and (k != "buy" or v.development_remaining))
    if not goals:
        return ()
    rates = tuple(bank_rate(v.board.ports, v.buildings, v.seat, r) for r in range(5))
    c = claims(v.board, v.buildings, v.robber)
    hand, bank = after_swap(v, anchor, rates)
    funded = tuple(COSTS[k] for k,w in goals if k != "road" and covers(hand, COSTS[k]))
    before = value(hand, payouts(c, bank, v.seat), goals, mode=mode)
    result = []
    for a in pool:
        s = bot.score(v, a)
        if s < base - 2.25 or s >= 100:
            continue
        h, b = after_swap(v, a, rates)
        if any(not covers(h, k) for k in funded):
            continue
        gain = value(h, payouts(c, b, v.seat), goals, mode=mode) - before
        if gain > .015:
            result.append((a, s-base, gain))
    return tuple(result)


def select(anchor, options, *, weight):
    row = max(options, key=lambda z: (z[1] + weight * z[2], z[0].args), default=None)
    if row is None:
        return anchor, 0., 0.
    a, gap, gain = row
    return (a if gap + weight * gain > .06 else anchor), gap, gain


def configure(x):
    if not isinstance(x, dict) or set(x) != {"mode", "weight"}:
        raise ValueError("Invalid trade payout fields")
    mode, weight = x["mode"], x["weight"]
    if mode not in MODES or type(weight) not in (float,int) or not isfinite(weight) or not 0 <= weight <= 5:
        raise ValueError("Invalid trade payout values")
    return mode, weight


class TradeRollBundleBot(WinningOfferBot):
    def __init__(self, *args, offer, trade_roll_bundle):
        super().__init__(*args, offer=offer)
        self.trade_roll_bundle = trade_roll_bundle
        self.roll_bundle_info = None

    def choose(self, view):
        self.roll_bundle_info = None
        locked = bool(self.cert_queue)
        anchor = super().choose(view)
        mode, weight = self.trade_roll_bundle
        if not weight:
            return anchor
        menu = options(self, view, anchor, locked=locked, mode=mode)
        revised, gap, gain = select(anchor, menu, weight=weight)
        if menu:
            self.roll_bundle_info = anchor, revised, gap, gain
        return revised


def policy(seed, seat, c):
    if c.get("architecture") != ARCH:
        return older(seed, seat, c)
    return TradeRollBundleBot(seed, seat, parameters(c["parameters"]), read_snake(c["snake"]),
        read_cards(c["cards"]), read_counter(c["counteroffer"]), read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]), read_defense(c["trade_defense"]), read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]), trade_roll_bundle=configure(c["trade_roll_bundle"]))
