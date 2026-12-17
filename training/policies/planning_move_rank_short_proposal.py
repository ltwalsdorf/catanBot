"""Propose a near-term gain with a separately learned terminal guard."""
from math import isfinite

from planning_move_rank_stratified import NAMES, StratifiedMoveRankBot, menu
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH = "planning-move-rank-short-proposal-v1"
SHORT_GAIN = .25
TERMINAL_FLOOR = -.01


def settings(config):
    short, terminal = (tuple(float(x) for x in config[k])
                       for k in ("short_coefficients", "terminal_coefficients"))
    if any(len(head) != len(NAMES) or not all(map(isfinite, head))
           for head in (short, terminal)):
        raise ValueError("Invalid move rank heads")
    return short, terminal


def select(rows, heads, guard=True):
    """Return the anchor or the best eligible improvement; anchor is row zero."""
    short, terminal = heads
    anchor = rows[0]
    def change(head, x):
        return sum(w * (a - b) for w, a, b in zip(head, x, anchor))
    eligible = []
    for index, row in enumerate(rows[1:], 1):
        near = change(short, row)
        end = change(terminal, row)
        if near >= SHORT_GAIN and (not guard or end >= TERMINAL_FLOOR):
            eligible.append((near, -index, index))
    return max(eligible)[2] if eligible else 0


class ShortProposalBot(StratifiedMoveRankBot):
    def choose(self, v):
        # Inherited constructor and accounting, but leave the old blend unused.
        locked = bool(self.cert_queue)
        a = WinningOfferBot.choose(self, v)
        if locked or self.last_certificate or self.last_winning_quote or v.offer is not None:
            return a
        options = menu(self, v, a, False)
        if not options:
            return a
        index = select([row[1] for row in options], self.rank)
        self.rank_changes += bool(index)
        return options[index][0]


def policy(seed, seat, cfg):
    if cfg.get("architecture") != ARCH:
        return older(seed, seat, cfg)
    return ShortProposalBot(seed, seat, parameters(cfg["parameters"]), read_snake(cfg["snake"]),
        read_cards(cfg["cards"]), read_counter(cfg["counteroffer"]), read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]), read_defense(cfg["trade_defense"]),
        read_commit(cfg["commit_finish"]), offer=read_offer(cfg["winning_offer"]),
        rank=settings(cfg["move_rank"]))
