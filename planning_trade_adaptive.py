"""Adapt asking prices to public bids and observed rival responses."""
from dataclasses import dataclass, fields
from math import isfinite
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_premium import PremiumBot, policy as older, read_premium
from planning_v2 import parameters


@dataclass(frozen=True)
class TradeAdaptive:
    memory: float
    caution: float
    demand: float
    fallback: float


def read_adaptive(raw):
    if not isinstance(raw,dict) or set(raw)!={f.name for f in fields(TradeAdaptive)}:
        raise ValueError("Invalid adaptive trade fields")
    if any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=5 for x in raw.values()):
        raise ValueError("Invalid adaptive trade coefficient")
    return TradeAdaptive(**raw)


class AdaptiveTradeBot(PremiumBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,adaptive):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium)
        self.seat=seat
        self.adaptive=adaptive
        self.live_offer=None
        self.responses_seen={}
        self.observed_demand={}

    @staticmethod
    def _price(offer):
        return sum(offer.take) if sum(offer.give)==1 and sum(offer.take) in (2,3) else None

    def _record(self,offer,responder,accepted):
        price=self._price(offer)
        if price and offer.maker!=responder:
            # Unaffordable rejected prices are still evidence about conversion;
            # the separate resource model estimates current affordability.
            key=(responder,price)
            hits,misses=self.responses_seen.get(key,(0.,0.))
            self.responses_seen[key]=(.88*hits+int(accepted),.88*misses+int(not accepted))

    def observe(self,view):
        super().observe(view)
        for e in view.events:
            if e.kind in ("offer","counter"):
                offer=e.data[0]
                if e.kind=="counter" and self.live_offer is not None:
                    self._record(self.live_offer,offer.maker,False)
                self.live_offer=offer
                if sum(offer.take)==1:
                    resource=offer.take.index(1)
                    key=(offer.maker,resource)
                    self.observed_demand[key]=self.observed_demand.get(key,0)*.7+min(3,sum(offer.give))
            elif e.kind in ("accept","reject") and self.live_offer is not None:
                self._record(self.live_offer,e.data[0],e.kind=="accept")
            elif e.kind in ("trade","cancel","turn","end"):
                self.live_offer=None
                if e.kind=="turn":
                    self.observed_demand={k:.91*v for k,v in self.observed_demand.items() if v>.03}

    def premium_options(self,view,rival,outgoing,hint,proactive=False):
        p=self.adaptive
        for prior,take in super().premium_options(view,rival,outgoing,hint,proactive):
            count=sum(take)
            wins,misses=self.responses_seen.get((rival,count),(0.,0.))
            other_wins,other_misses=self.responses_seen.get((rival,5-count),(0.,0.))
            wins+=.25*other_wins
            misses+=.25*other_misses
            evidence=(wins-.50*misses)/(2.5+wins+misses)
            demand=self.observed_demand.get((rival,outgoing),0)+(.5*sum(hint) if hint else 0.)
            multiplier=max(.08,1+p.memory*evidence+p.demand*min(.45,demand*.08))
            margin=p.caution*.028*(count-1)*(1+int(proactive))
            score=prior*multiplier-margin
            floor=p.fallback*.055*(1+int(proactive))
            if score>floor:
                yield score,take


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-adaptive-v1":
        return older(seed,seat,config)
    return AdaptiveTradeBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                            read_cards(config["cards"]),read_counter(config["counteroffer"]),
                            read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                            read_adaptive(config["trade_adaptive"]))
