"""Prefer building payouts that survive concentrated, publicly predictable robber pressure."""
from math import isfinite
from board import TILES, TOUCHES
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH = "planning-build-resilience-v1"
MODES = ("targeted", "uniform")


def blocked_cost(view, addition, *, mode):
    """Expected marginal cost of losing one productive tile, in weighted pips."""
    seat = view.seat
    totals = [0] * 5
    tiles = []
    for i, resource in enumerate(view.board.resources):
        if resource is None:
            continue
        pip = 6 - abs(7 - view.board.numbers[i])
        units = sum(b[1] for v in TILES[i] if (b := view.buildings[v]) and b[0] == seat)
        units += addition is not None and i in TOUCHES[addition]
        if units:
            output = pip * units
            tiles.append((i, resource, output))
            totals[resource] += output
    if not tiles:
        return 0.
    # The present robber remains an extra risk in both arms. The rest of the
    # probability mass predicts a future block; only target selection differs.
    weights = [1. if mode == "uniform" else output ** 2 for _, _, output in tiles]
    losses = [output / (1. + (totals[r] - output) / 8.) for _, r, output in tiles]
    current = sum(loss for (tile, _, _), loss in zip(tiles, losses) if tile == view.robber)
    return .25 * current + .75 * sum(w * x for w, x in zip(weights, losses)) / sum(weights)


def options(bot, view, anchor, *, locked, mode):
    if type(locked) is not bool or mode not in MODES:
        raise ValueError("Invalid lock or robber mode")
    if (locked or bot.last_certificate or bot.last_winning_quote or view.phase != "main"
            or view.offer is not None or anchor.kind not in ("settlement", "city")
            or view.scores[view.seat] >= 9):
        return ()
    alternatives = [a for a in view.actions if a.kind == anchor.kind and a != anchor]
    if not alternatives:
        return ()
    ref = bot.score(view, anchor)
    if ref >= 100:
        return ()
    before = blocked_cost(view, anchor.args[0], mode=mode)
    result = []
    for a in alternatives:
        gap = bot.score(view, a) - ref
        if gap >= -2.5 and ref + gap < 100:
            gain = before - blocked_cost(view, a.args[0], mode=mode)
            if gain > .02:
                result.append((a, gap, gain))
    return tuple(result)


def select(anchor, options, *, weight):
    row = max(options, key=lambda z: (z[1] + weight * z[2], z[0].args), default=None)
    if row is None:
        return anchor, 0., 0.
    a, gap, gain = row
    return (a if gap + weight * gain > .06 else anchor), gap, gain


def configure(x):
    if not isinstance(x, dict) or set(x) != {"mode", "weight"}:
        raise ValueError("Invalid resilience fields")
    mode, weight = x["mode"], x["weight"]
    if mode not in MODES or type(weight) not in (float, int) or not isfinite(weight) or not 0 <= weight <= 5:
        raise ValueError("Invalid resilience values")
    return mode, weight


class BuildResilienceBot(WinningOfferBot):
    def __init__(self, *args, offer, build_resilience):
        super().__init__(*args, offer=offer)
        self.build_resilience = build_resilience
        self.resilience_info = None

    def choose(self, view):
        self.resilience_info = None
        locked = bool(self.cert_queue)
        anchor = super().choose(view)
        mode, weight = self.build_resilience
        if not weight:
            return anchor
        menu = options(self, view, anchor, locked=locked, mode=mode)
        revised, gap, gain = select(anchor, menu, weight=weight)
        if menu:
            self.resilience_info = anchor, revised, gap, gain
        return revised


def policy(seed, seat, c):
    if c.get("architecture") != ARCH:
        return older(seed, seat, c)
    return BuildResilienceBot(seed, seat, parameters(c["parameters"]), read_snake(c["snake"]),
        read_cards(c["cards"]), read_counter(c["counteroffer"]), read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]), read_defense(c["trade_defense"]), read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]), build_resilience=configure(c["build_resilience"]))
