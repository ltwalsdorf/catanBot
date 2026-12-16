"""Apply market specialists by counterparty, using only public negotiation history."""
from contextlib import contextmanager
from dataclasses import replace
from planning_winning_offer import WinningOfferBot, policy as older, parameters, read_snake, read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer

ARCH = "planning-partner-condition-v1"
MODES = ("always", "quiet", "responsive")
TUNES = ("selective", "extractive")


class PublicPrices:
    def __init__(self):
        self.record = [[] for _ in range(4)]
        self.pending = None
        self.turn = 0

    def observe(self, v):
        for event in v.events:
            if event.kind in ("offer", "counter"):
                nxt = event.data[0]
                if event.kind == "counter" and self.pending:
                    self.note(nxt.maker, self.pending, self.turn, False, responder=True)
                self.pending = nxt
            elif event.kind == "reject" and self.pending:
                self.note(event.data[0], self.pending, self.turn, False, responder=True)
            elif event.kind == "trade":
                o = event.data[0]
                self.note(o.target, o, self.turn, True, responder=True)
                self.note(o.maker, o, self.turn, True, responder=False)
                self.pending = None
            elif event.kind in ("cancel", "turn", "win"):
                self.pending = None
                if event.kind == "turn":
                    self.turn += 1

    def note(self, seat, offer, turn, paid, responder):
        delta = sum(offer.take)-sum(offer.give)
        if (delta if responder else -delta) > 0:
            self.record[seat].append((turn, int(paid)))

    def evidence(self, seat, turn):
        n = p = 0
        for t, y in reversed(self.record[seat]):
            if t < turn-36:
                break
            n += 1
            p += y
        return n, p


def settings(deal, premium, defense, tune):
    if tune == "selective":
        return (replace(deal,counter=1.83,risk=.54,urgency=.20),
                replace(premium,minimum=1.42,premium=.28,opening=1.62,scarcity=1.04,protection=1.94),
                replace(defense,opponent=.56,reserve=.18))
    if tune == "extractive":
        return (replace(deal,counter=2.40,risk=.44,urgency=.14),
                replace(premium,minimum=1.16,premium=.51,opening=2.65,scarcity=1.02,protection=2.02),
                replace(defense,opponent=.46,reserve=.14))
    raise ValueError("Unknown negotiation tune")


def read(raw):
    if (not isinstance(raw,dict) or set(raw)!={"mode","tune","evidence"} or raw["mode"] not in MODES
            or raw["tune"] not in TUNES or type(raw["evidence"]) is not int or not 2<=raw["evidence"]<=4):
        raise ValueError("Invalid partner condition")
    return raw["mode"],raw["tune"],raw["evidence"]


class PartnerBot(WinningOfferBot):
    def __init__(self,*a,condition,**kw):
        super().__init__(*a,**kw)
        self.mode,tune,self.minimum_observations = condition
        self.prices=PublicPrices()
        self.special=settings(self.deal,self.premium,self.trade_defense,tune)

    def observe(self,v):
        super().observe(v)
        self.prices.observe(v)

    def active(self,v,seat):
        if self.mode=="always":
            return True
        n,p=self.prices.evidence(seat,v.turn)
        if self.mode=="quiet":
            return n>=self.minimum_observations and p==0
        return n>=self.minimum_observations and p>=1 and 3*p>=n

    @contextmanager
    def adjusted(self):
        base=self.deal,self.premium,self.trade_defense
        self.deal,self.premium,self.trade_defense=self.special
        try:
            yield
        finally:
            self.deal,self.premium,self.trade_defense=base

    def offers(self,v):
        eligible={s for s,h in enumerate(v.hand_sizes) if h and s!=v.seat and self.active(v,s)}
        if not eligible:
            yield from super().offers(v)
            return
        rivals={s for s,h in enumerate(v.hand_sizes) if h and s!=v.seat}
        if eligible!=rivals:
            yield from ((value,a) for value,a in super().offers(v) if a.args[0] not in eligible)
        with self.adjusted():
            rows=list(super().offers(v))
        yield from ((value,a) for value,a in rows if a.args[0] in eligible)

    def choose(self,v):
        if v.offer is not None and v.seat in (v.offer.maker,v.offer.target):
            rival=v.offer.target if v.seat==v.offer.maker else v.offer.maker
            if self.active(v,rival):
                with self.adjusted():
                    return super().choose(v)
        return super().choose(v)


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return PartnerBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),read_cards(cfg["cards"]),
                      read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                      read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
                      offer=read_offer(cfg["winning_offer"]),condition=read(cfg["partner_condition"]))
