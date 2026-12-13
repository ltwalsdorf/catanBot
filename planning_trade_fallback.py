"""Keep premium counters, but stop pushing expensive first offers on reluctant rivals."""
from dataclasses import dataclass, fields
from math import isfinite
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_premium import PremiumBot,read_premium,policy as older
from planning_v2 import parameters


@dataclass(frozen=True)
class TradeFallback:
    threshold: float
    decay: float
    same_turn: float
    counter_weight: float


def read_fallback(raw):
    if not isinstance(raw,dict) or set(raw)!={f.name for f in fields(TradeFallback)}:
        raise ValueError("Invalid trade fallback fields")
    for k,v in raw.items():
        ceiling=8 if k=="threshold" else (3 if k=="same_turn" else 1)
        if type(v) not in (int,float) or not isfinite(v) or not 0<=v<=ceiling:
            raise ValueError("Invalid trade fallback coefficient")
    return TradeFallback(**raw)


class FallbackBot(PremiumBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,fallback):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium)
        self.fallback_seat=seat
        self.fallback=fallback
        self.proactive_pending=None
        self.premium_resistance=[0.]*4
        self.declined_this_turn=set()

    def _observe_quote(self,seat,weight):
        if self.proactive_pending!=seat:
            return
        self.proactive_pending=None
        if weight>0:
            self.premium_resistance[seat]=min(8,self.premium_resistance[seat]+weight)
            self.declined_this_turn.add(seat)
        elif weight<0:
            self.premium_resistance[seat]*=.35
            self.declined_this_turn.discard(seat)

    def observe(self,view):
        super().observe(view)
        for e in view.events:
            if e.kind=="offer":
                o=e.data[0]
                self.proactive_pending=o.target if o.maker==self.fallback_seat and sum(o.give)==1 and sum(o.take) in (2,3) else None
            elif e.kind=="reject":
                self._observe_quote(e.data[0],1.)
            elif e.kind=="counter":
                self._observe_quote(e.data[0].maker,self.fallback.counter_weight)
            elif e.kind=="accept":
                self._observe_quote(e.data[0],-1.)
            elif e.kind in ("cancel","trade"):
                self.proactive_pending=None
            elif e.kind=="turn":
                self.proactive_pending=None
                self.declined_this_turn.clear()
                self.premium_resistance=[v*self.fallback.decay for v in self.premium_resistance]

    def premium_options(self,view,rival,outgoing,hint,proactive=False):
        if proactive and self.fallback.threshold:
            p=self.fallback
            penalty=self.premium_resistance[rival]+p.same_turn*(rival in self.declined_this_turn)
            if penalty>=p.threshold:
                # The inherited offer loop keeps the original one-for-one.
                # This does not add a move to the parent's legal candidates.
                return
        yield from super().premium_options(view,rival,outgoing,hint,proactive)


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-fallback-v1":
        return older(seed,seat,config)
    return FallbackBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                       read_cards(config["cards"]),read_counter(config["counteroffer"]),
                       read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                       read_fallback(config["trade_fallback"]))
