"""One balanced same-turn retry after a failed targeted premium opener."""
from dataclasses import dataclass, fields
from math import isfinite
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot,read_monopoly
from planning_snake import read_snake
from planning_trade_premium import PremiumBot,read_premium,policy as older
from planning_v2 import parameters
from simulator import Action


@dataclass(frozen=True)
class TradeRetry:
    minimum: float
    scale: float
    original_bonus: float


def read_retry(raw):
    if not isinstance(raw,dict) or set(raw)!={f.name for f in fields(TradeRetry)}:
        raise ValueError("Invalid retry fields")
    if any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=5 for x in raw.values()):
        raise ValueError("Invalid retry coefficient")
    return TradeRetry(**raw)


class RetryBot(PremiumBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,retry):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium)
        self.retry_seat=seat
        self.retry_config=retry
        self.original_quote=None
        self.failed_quote=None
        self.retry_context=False

    def observe(self,view):
        super().observe(view)
        for e in view.events:
            if e.kind=="offer":
                o=e.data[0]
                self.failed_quote=None
                self.original_quote=o if (o.maker==self.retry_seat and type(o.target) is int
                                           and sum(o.give)==1 and sum(o.take) in (2,3)) else None
            elif e.kind=="reject" and self.original_quote and e.data[0]==self.original_quote.target:
                self.failed_quote=self.original_quote
                self.original_quote=None
            elif e.kind in ("counter","accept","trade","cancel","turn"):
                self.original_quote=None
                self.failed_quote=None

    def offers(self,view):
        if not self.retry_context:
            yield from super().offers(view)
            return
        o=self.failed_quote
        p=self.retry_config
        for score,a in MonopolyBot.offers(self,view):
            target,give,take=a.args
            if target!=o.target or give!=o.give or sum(give)!=1 or sum(take)!=1:
                continue
            if score<p.minimum:
                continue
            bonus=p.original_bonus if all(x<=y for x,y in zip(take,o.take)) else 0.
            yield score*p.scale+bonus,a

    def choose(self,view):
        if (not self.failed_quote or self.last_offer!=view.turn or view.phase!="main" or view.offer
                or Action("offer") not in view.actions or not self.retry_config.scale):
            return super().choose(view)
        self.retry_context=True
        previous=self.last_offer
        self.last_offer=-1
        try:
            result=super().choose(view)
        finally:
            self.last_offer=previous
            self.retry_context=False
        if result.kind=="offer":
            self.failed_quote=None
        return result


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-retry-v1":
        return older(seed,seat,config)
    return RetryBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                    read_cards(config["cards"]),read_counter(config["counteroffer"]),
                    read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                    read_retry(config["trade_retry"]))
