"""Learn what to do in main play after a completed own action this turn."""
from math import isfinite
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH = "planning-turn-continuations-v1"
KINDS = ("city", "settlement", "road", "bank", "buy", "end")
HISTORY = ("city", "settlement", "road", "bank", "buy", "trade", "development")
STAGES = ("opening", "engine", "race")


def observed(prev, v):
    """Track completed economic actions and dev plays after a turn boundary."""
    for e in v.events:
        if e.kind == "turn":
            prev = ""
        elif e.kind == "trade" and v.seat in (e.data[0].maker, e.data[0].target):
            prev = "trade"
        elif e.kind == "build" and e.data[0] == v.seat and any(e.data[-1]):
            prev = e.data[1]
        elif e.kind in ("buy", "bank_trade", "development") and e.data[0] == v.seat:
            prev = "bank" if e.kind == "bank_trade" else e.kind
    return prev


def stage(v):
    return "race" if max(v.scores) >= 7 else "opening" if v.turn < 30 else "engine"


def eligible(bot, v, a, queued, previous):
    return (previous in HISTORY and not queued and not bot.last_certificate
            and not bot.last_winning_quote and v.phase == "main" and v.offer is None
            and a.kind in KINDS and v.scores[v.seat] < 8)


def menu(bot, v, anchor):
    """A distinct legal action type; rank placements/exchanges as the parent does."""
    base = bot.score(v, anchor)
    if base >= 100:
        return ()
    best = {}
    for a in v.actions:
        if a.kind not in KINDS or a.kind == anchor.kind:
            continue
        score = bot.score(v, a)
        if score >= 100:
            return ()
        if a.kind not in best or score > best[a.kind][0]:
            best[a.kind] = (score, a)
    return tuple((best[k][1], round(best[k][0] - base, 6)) for k in KINDS if k in best)


def key(st, previous, anchor, alternative):
    return ":".join((st, previous, anchor, alternative))


def choices(table, st, previous, anchor, alternatives):
    rows = [(table.get(key(st, previous, anchor.kind, a.kind), 0.), gap, a)
            for a, gap in alternatives]
    top = max(rows, key=lambda row: row[:2], default=None)
    return top[2] if top and top[0] > 0 else anchor


def configure(cfg):
    if not isinstance(cfg, dict) or set(cfg) != {"table"} or type(cfg["table"]) is not dict:
        raise ValueError("Invalid continuation configuration")
    table = cfg["table"]
    if len(table) > 155:
        raise ValueError("Continuation table exceeds mobile size budget")
    for k, v in table.items():
        parts = k.split(":")
        if (len(parts) != 4 or parts[0] not in STAGES or parts[1] not in HISTORY
                or not all(p in KINDS for p in parts[2:]) or parts[2] == parts[3]
                or type(v) not in (float, int) or not isfinite(v) or not 0 < v <= 1.5):
            raise ValueError("Invalid continuation row")
    return dict(table)


class ContinuationBot(WinningOfferBot):
    def __init__(self, *args, offer, continuations):
        super().__init__(*args, offer=offer)
        self.continuations = continuations
        self.continuation_recent = ""
        self.changed_turn = -1
        self.last_continuation = None

    def observe(self, v):
        super().observe(v)
        self.continuation_recent = observed(self.continuation_recent, v)

    def choose(self, v):
        self.last_continuation = None
        queued = bool(self.cert_queue)
        a = super().choose(v)
        past = self.continuation_recent
        if (self.changed_turn == v.turn or not eligible(self, v, a, queued, past)
                or not any(key(stage(v), past, a.kind, k) in self.continuations for k in KINDS)):
            return a
        b = choices(self.continuations, stage(v), past, a, menu(self, v, a))
        if b != a:
            self.changed_turn = v.turn
            self.last_continuation = (past, a, b)
        return b


def policy(seed, seat, cfg):
    if cfg.get("architecture") != ARCH:
        return older(seed, seat, cfg)
    return ContinuationBot(seed, seat, parameters(cfg["parameters"]), read_snake(cfg["snake"]),
        read_cards(cfg["cards"]), read_counter(cfg["counteroffer"]), read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]), read_defense(cfg["trade_defense"]),
        read_commit(cfg["commit_finish"]), offer=read_offer(cfg["winning_offer"]),
        continuations=configure(cfg["continuations"]))
