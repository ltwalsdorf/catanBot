"""Fit different specialization strengths for the initial and return picks."""
from dataclasses import replace
from math import isfinite
from planning_winning_offer import (
    WinningOfferBot, policy as older, parameters, read_snake, read_cards,
    read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer,
)

ARCH = "planning-split-draft-v1"
STRENGTHS = (-1, 0, 1)


def read(raw):
    if (not isinstance(raw, list) or len(raw) != 2 or any(
        type(k) is not int or k not in STRENGTHS for k in raw
    )):
        raise ValueError("Expected two bounded split-draft strengths")
    return tuple(raw)


def specialize(p, level):
    # Positive shifts from diversified settlement/road pairs to city engines;
    # negative retains more wood/brick and diversity in the snake objective.
    assert type(level) is int and level in STRENGTHS
    return replace(p, city=min(4., p.city * (1 + .45*level)),
                   synergy=min(4., p.synergy * (1 - .38*level)),
                   road=min(4., p.road * (1 - .40*level)))


class SplitDraftBot(WinningOfferBot):
    def __init__(self, *a, split_draft, **kw):
        super().__init__(*a, **kw)
        self.strengths = split_draft
        self.draft = tuple(specialize(self.lookahead, k) for k in split_draft)
        self.draft_pick = None

    def choose(self, v):
        self.draft_pick = None
        if v.phase != "setup_settlement":
            return super().choose(v)
        second = int(any(b and b[0] == v.seat for b in v.buildings))
        old = self.lookahead
        try:
            self.lookahead = self.draft[second]
            action = super().choose(v)
        finally:
            self.lookahead = old
        self.draft_pick = second, self.strengths[second], action
        return action


def policy(seed, seat, cfg):
    if cfg.get("architecture") != ARCH:
        return older(seed, seat, cfg)
    return SplitDraftBot(
        seed, seat, parameters(cfg["parameters"]), read_snake(cfg["snake"]),
        read_cards(cfg["cards"]), read_counter(cfg["counteroffer"]),
        read_monopoly(cfg["monopoly"]), read_premium(cfg["trade_premium"]),
        read_defense(cfg["trade_defense"]), read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]), split_draft=read(cfg["split_draft"]),
    )
