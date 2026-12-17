"""Rank a fixed fraction of proposed moves by calibrating on development boards."""
from math import isfinite

from planning_move_rank_short_proposal import TERMINAL_FLOOR, settings
from planning_move_rank_stratified import StratifiedMoveRankBot, menu
from planning_winning_offer import (WinningOfferBot, parameters, policy as older,
    read_cards, read_commit, read_counter, read_defense, read_monopoly,
    read_offer, read_premium, read_snake)

ARCH = "planning-move-rank-coverage-v1"
METHODS = ("guarded", "short_only", "terminal_only")


def proposal(rows, heads, method):
    if method not in METHODS:
        raise ValueError("Unknown comparison")
    if not rows:
        raise ValueError("Missing incumbent action")
    short, terminal = heads
    anchor = rows[0]
    best_index, best = 0, 0.
    for i, row in enumerate(rows[1:], 1):
        diff = tuple(a-b for a,b in zip(row, anchor))
        term = sum(w*x for w,x in zip(terminal, diff))
        if method == "guarded" and term < TERMINAL_FLOOR:
            continue
        score = term if method == "terminal_only" else sum(w*x for w,x in zip(short, diff))
        if score > best:
            best_index, best = i, score
    return best_index, best


def decode(config):
    threshold = float(config["threshold"])
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("Expected a finite nonnegative threshold")
    return settings(config), threshold


class CoverageRankBot(StratifiedMoveRankBot):
    def choose(self, v):
        locked = bool(self.cert_queue)
        a = WinningOfferBot.choose(self, v)
        if locked or self.last_certificate or self.last_winning_quote or v.offer is not None:
            return a
        options = menu(self, v, a, False)
        if not options:
            return a
        heads, cutoff = self.rank
        idx, score = proposal([p[1] for p in options], heads, "guarded")
        if idx and score >= cutoff:
            self.rank_changes += 1
            return options[idx][0]
        return a


def policy(seed, seat, cfg):
    if cfg.get("architecture") != ARCH:
        return older(seed,seat,cfg)
    return CoverageRankBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),
        read_commit(cfg["commit_finish"]),offer=read_offer(cfg["winning_offer"]),
        rank=decode(cfg["move_rank"]))
