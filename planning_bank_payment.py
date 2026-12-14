"""Keep the incumbent's maritime target, learn when to change its payment."""
from math import isfinite

from board import EDGES, NEIGHBORS, TILES
from planning_port_bridge import build_sites
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import Action, COSTS, available_road_sites, bank_rate, covers
from weighted_bot import build_deficit

ARCH = "planning-bank-payment-v1"
EXPAND = (2, 2, 1, 1, 0)
MODES = ("coverage", "efficiency", "balanced", "city")


def settings(cfg):
    keys = {"mode", "margin"}
    if not isinstance(cfg, dict) or set(cfg) != keys:
        raise ValueError("Invalid bank payment fields")
    mode, margin = cfg["mode"], cfg["margin"]
    if mode not in MODES or type(margin) not in (int, float) or not isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError("Invalid bank payment settings")
    return mode, margin


def rate_table(v):
    return tuple(bank_rate(v.board.ports, v.buildings, v.seat, i) for i in range(5))


def exchange(hand, bank, outgoing, incoming, rates):
    rate = rates[outgoing]
    assert outgoing != incoming and hand[outgoing] >= rate and bank[incoming] > 0
    return (tuple(n - rate * (i == outgoing) + (i == incoming) for i, n in enumerate(hand)),
            tuple(n + rate * (i == outgoing) - (i == incoming) for i, n in enumerate(bank)))


def objectives(v):
    kinds = {a.kind for a in build_sites(v)}
    roads = available_road_sites(v.buildings, v.roads, v.seat)
    if roads:
        kinds.add("road")
    if v.development_remaining:
        kinds.add("buy")
    if ("settlement" not in kinds and roads and v.buildings.count((v.seat, 1)) < 5
        and any(v.buildings[i] is None and all(v.buildings[j] is None for j in NEIGHBORS[i])
                for e in roads for i in EDGES[e])):
        kinds.add("expand")
    return tuple((k, COSTS[k] if k != "expand" else EXPAND) for k in sorted(kinds))


def access(hand, bank, rates, goals):
    """Source affordability and exact one-further-maritime project access."""
    immediate = tuple(k for k, cost in goals if covers(hand, cost))
    fallback = set(immediate)
    for k, cost in goals:
        if k in fallback or build_deficit(hand, cost) != 1:
            continue
        target = next(i for i, n in enumerate(cost) if hand[i] < n)
        if bank[target] and any(i != target and n - rates[i] >= cost[i] for i, n in enumerate(hand)):
            fallback.add(k)
    return frozenset(immediate), frozenset(fallback)


def gains(v):
    """One public frozen-board production draw, including current robber and shortages."""
    all_gains = [[0] * 5 for _ in range(13)]
    own = [[0] * 5 for _ in range(13)]
    for idx, (r, n) in enumerate(zip(v.board.resources, v.board.numbers)):
        if r is None or idx == v.robber:
            continue
        for i in TILES[idx]:
            b = v.buildings[i]
            if b:
                s, count = b
                all_gains[n][r] += count
                if s == v.seat:
                    own[n][r] += count
    return tuple((6 - abs(7 - n), tuple(own[n]), tuple(all_gains[n])) for n in range(2, 13))


def expected(hand, bank, goals, production, mode):
    # Goal shapes and pip draws are public estimates, not future live rolls.
    weights = {"city": 1.25, "settlement": 1.14, "expand": .85, "road": .24, "buy": .58}
    if mode == "city":
        weights.update(city=1.50, buy=.66, expand=.44, settlement=.95, road=.18)
    def value(h):
        scores = sorted(
            (weights[k] * (1., .47, .19, .065)[min(3, int(build_deficit(h, c)))]
             for k, c in goals), reverse=True)
        return (scores[0] + .26 * sum(scores[1:])) if scores else 0.
    if mode == "efficiency":
        return value(hand)
    total = 0.
    for pips, own, all_need in production:
        drawn = tuple(h + (x if y <= left else 0) for h, x, y, left in zip(hand, own, all_need, bank))
        total += pips * value(drawn)
    return .32 * value(hand) + .68 * total / 36


def options(v, anchor):
    if anchor.kind != "bank" or anchor not in v.actions or v.phase != "main" or v.offer is not None:
        return None
    _, target = anchor.args
    options = tuple(a for a in v.actions if a.kind == "bank" and a != anchor and a.args[1] == target)
    if not options:
        return None
    rates, goals = rate_table(v), objectives(v)
    h, b = exchange(v.hand, v.bank, *anchor.args, rates)
    protected, fallback = access(h, b, rates, goals)
    alt = []
    for a in options:
        x, y = exchange(v.hand, v.bank, *a.args, rates)
        active, possible = access(x, y, rates, goals)
        if protected <= active and fallback <= possible:
            alt.append((a, x, y, tuple(sorted(active)), tuple(sorted(possible))))
    return (h, b, tuple(sorted(protected)), tuple(sorted(fallback))), tuple(alt), rates, goals, len(options)


def choose_payment(v, anchor, cfg):
    possible = options(v, anchor)
    if possible is None:
        return anchor, None
    base, alt, rates, goals, raw_n = possible
    mode, margin = cfg
    forecast = gains(v) if mode != "efficiency" else ()
    def rank(a, h, b):
        epsilon = {"efficiency": .23, "coverage": .045, "balanced": .115, "city": .072}[mode]
        # This preserves spendable cards as well as project timing. The threshold
        # is on improvement relative to the exact same incumbent exchange.
        return expected(h, b, goals, forecast, mode) - epsilon * rates[a.args[0]]
    base_value = rank(anchor, *base[:2]) if alt else 0.
    rows = tuple((rank(a, h, b) - base_value, a, active, second)
                 for a, h, b, active, second in alt)
    best = max(rows, key=lambda r: r[0], default=None)
    return (best[1] if best and best[0] > margin else anchor), (base[2], base[3], raw_n, rows)


class BankPaymentBot(WinningOfferBot):
    def __init__(self, *args, offer, payment):
        super().__init__(*args, offer=offer)
        self.payment = payment
        self.payment_audit = None

    def choose(self, v):
        was_locked = bool(self.cert_queue and v.turn == self.cert_turn and self.cert_queue[0] in v.actions)
        a = super().choose(v)
        self.payment_audit = None
        if a.kind != "bank" or was_locked or self.last_certificate or self.last_winning_quote:
            return a
        selected, details = choose_payment(v, a, self.payment)
        self.payment_audit = (a, selected, details)
        return selected


def policy(seed, seat, cfg):
    if cfg.get("architecture") != ARCH:
        return older(seed, seat, cfg)
    return BankPaymentBot(seed, seat, parameters(cfg["parameters"]), read_snake(cfg["snake"]),
        read_cards(cfg["cards"]), read_counter(cfg["counteroffer"]), read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]), read_defense(cfg["trade_defense"]), read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]), payment=settings(cfg["bank_payment"]))
