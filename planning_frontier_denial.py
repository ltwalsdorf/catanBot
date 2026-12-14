"""Value expanding into sites that leave a strong rival no comparable fallback."""
from functools import lru_cache
from math import isfinite

from board import EDGES, INCIDENT, TOUCHES, settlement_site_open
from planning_winning_offer import (WinningOfferBot, policy as older, parameters,
    read_snake, read_cards, read_counter, read_monopoly, read_premium, read_defense,
    read_commit, read_offer)
from simulator import available_road_sites

ARCH = "planning-frontier-denial-v1"


@lru_cache(maxsize=8192)
def frontier(buildings, roads, seat, depth):
    """Earliest legal road distance for each open site (public geometry only)."""
    if buildings.count((seat, 1)) >= 5:
        return ()
    found = {v: 0 for v in range(len(buildings))
             if settlement_site_open(buildings, v) and any(roads[e] == seat for e in INCIDENT[v])}
    if depth:
        for edge in available_road_sites(buildings, roads, seat):
            for v in EDGES[edge]:
                if settlement_site_open(buildings, v):
                    found.setdefault(v, 1)
    return tuple(sorted(found.items()))


def quality(board, site):
    pips = sum(6 - abs(7 - board.numbers[t]) for t in TOUCHES[site] if board.numbers[t])
    return .22 + .78 * pips / 15 + .08 * any(site in (v,w) for v,w,_ in board.ports)


def capacity(view, buildings, q, mode):
    values = sorted((quality(view.board, v) * (.52 if d else 1.)
                     for v,d in frontier(buildings, view.roads, q, mode == "portfolio")),
                    reverse=True)
    # In count mode, each directly reachable high-quality site counts despite
    # substitutes. The bounded portfolio gives most value to the best option.
    if mode == "direct":
        return sum(values)
    return sum(w*v for w,v in zip((1.,.35,.10), values))


def menu(bot, v, action, queued, mode):
    if (v.phase != "main" or v.offer is not None or action.kind != "settlement"
            or queued or bot.last_certificate or bot.last_winning_quote
            or v.scores[v.seat] >= 9 or v.turn < 8):
        return ()
    alternatives = [a for a in v.actions if a.kind == "settlement" and a != action]
    if not alternatives:
        return ()
    base = bot.score(v, action)
    if base >= 100:
        return ()
    p = v.seat
    rivals = [q for q in range(4) if q != p]
    strength = {q: (.45 + .55 * (v.scores[q] / 9)**1.5) *
                (1. if (q-p)%4 == 1 else .84 if (q-p)%4 == 2 else .72) for q in rivals}
    old = {q: capacity(v, v.buildings, q, mode) for q in rivals}

    def denial(a):
        i, = a.args
        after = v.buildings[:i] + ((p,1),) + v.buildings[i+1:]
        values = sorted((max(0., old[q] - capacity(v, after, q, mode)) * strength[q]
                         for q in rivals), reverse=True)
        return values[0] + .30 * values[1]

    prior = denial(action)
    result = []
    for a in alternatives:
        rating = bot.score(v, a)
        if rating >= 100 or rating < base - 1.8:
            continue
        delta = denial(a) - prior
        if delta >= .025:
            result.append((a, rating-base, delta))
    return tuple(result)


def read(x):
    if not isinstance(x, dict) or set(x) != {"mode", "weight"}:
        raise ValueError("Invalid frontier denial fields")
    k,w = x["mode"], x["weight"]
    if k not in ("portfolio", "direct") or type(w) not in (int,float) or not isfinite(w) or not 0 <= w <= 6:
        raise ValueError("Invalid frontier denial coefficients")
    return k,w


class FrontierDenialBot(WinningOfferBot):
    def __init__(self,*args,offer,denial,collect=False):
        super().__init__(*args,offer=offer)
        self.denial = denial
        self.collect = collect
        self.denial_info = None

    def choose(self,v):
        self.denial_info = None
        queued = bool(self.cert_queue)
        a = super().choose(v)
        mode,w = self.denial
        if not w and not self.collect:
            return a
        options = menu(self,v,a,queued,mode)
        if not options:
            return a
        b,gap,denied = max(options,key=lambda z:(z[1]+w*z[2],z[0].args))
        if gap + w*denied <=0 or not w:
            b = a
        self.denial_info = a,b,gap,denied
        return b


def make(seed,seat,c,collect=False):
    return FrontierDenialBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),denial=read(c["frontier_denial"]),collect=collect)


def policy(seed,seat,c):
    return make(seed,seat,c) if c.get("architecture") == ARCH else older(seed,seat,c)
