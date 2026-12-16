"""Temper ordinary proactive quote beliefs without changing trade defense."""
from math import fsum, isfinite
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-market-temperature-v1"

def settings(c):
    if not isinstance(c,dict) or set(c)!={"adaptive","strength"} or type(c["adaptive"]) is not bool:
        raise ValueError("Invalid market temperature config")
    w=c["strength"]
    if type(w) not in (float,int) or not isfinite(w) or not 0<=w<=1:
        raise ValueError("Invalid market temperature")
    return c["adaptive"],w

def reweight(weights,adaptive,strength):
    """Temper the supported marginal, without adding impossible hands."""
    positive={h:w for h,w in weights.items() if w>0}
    if not strength or len(positive)<2:return weights
    total=fsum(positive.values())
    dist={h:w/total for h,w in positive.items()}
    if adaptive:
        # Invariant to overall scaling. Tilt ambiguous marginals more; a
        # near-point-mass should not be upended by very low-probability hands.
        uncertainty=(1-fsum(w*w for w in dist.values()))/(1-1/len(dist))
        strength*=max(0.,min(1.,uncertainty))
    if strength<.00001:return weights
    alpha=1-.75*strength
    out={h:w**alpha for h,w in dist.items()}
    den=fsum(out.values())
    return {h:w/den for h,w in out.items()}

class MarketTemperatureBot(WinningOfferBot):
    def __init__(self,*args,offer,market_temperature):
        super().__init__(*args,offer=offer)
        self.market_temperature=market_temperature
        self._market=False
        self._adjusted={}
        self.evaluations=0
        self.edits=0
    def beliefs(self,rival):
        prior=super().beliefs(rival)
        if not self._market:return prior
        if rival not in self._adjusted:
            nxt=reweight(prior,*self.market_temperature)
            self.evaluations+=len(prior)>1
            self.edits+=any(abs(nxt[h]-prior.get(h,0.))>1e-9 for h in nxt)
            self._adjusted[rival]=nxt
        return self._adjusted[rival]
    def offers(self,v):
        if (not self.market_temperature[1] or v.phase!="main" or v.offer is not None
                or active_seat(v)!=v.seat or v.scores[v.seat]>=8 or max(v.scores)>=9):
            yield from super().offers(v)
            return
        self._market=True
        self._adjusted={}
        try:
            rows=tuple(super().offers(v))
        finally:
            self._market=False
            self._adjusted={}
        yield from rows

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return MarketTemperatureBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),market_temperature=settings(c["market_temperature"]))
