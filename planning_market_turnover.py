"""Adapt ordinary spending to a dry domestic market using actual rival transfers."""
from collections import deque
from math import isfinite

from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate,covers
from weighted_bot import position_build_objectives

ARCH="planning-market-turnover-v1"


def settings(c):
    history,w=c["history"],c["weight"]
    if type(history) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=4:
        raise ValueError("Invalid market turnover configuration")
    return history,w


class Turnover:
    def __init__(self,seat):
        self.seat=seat
        self.turn=0
        self.rows=deque()

    def observe(self,events):
        for e in events:
            if e.kind=="turn":
                self.turn+=1
                while self.rows and self.rows[0][0]<self.turn-30:self.rows.popleft()
            elif e.kind in ("offer","trade") and e.viewers is None:
                o=e.data[0]
                if self.seat not in (o.maker,o.target):
                    self.rows.append((self.turn,e.kind))

    def depression(self):
        """Recent close-to-opener cadence vs a no-history prior and earlier window."""
        now=[k for t,k in self.rows if t>=self.turn-14]
        old=[k for t,k in self.rows if t<self.turn-14]
        # Completions can be counters; this is market turnover, not a
        # claimed probability that a specific offer is accepted.
        if now.count("offer")<4:return None
        p=(now.count("trade")+1.2)/(now.count("offer")+5.)
        prior=(old.count("trade")+1.2)/(old.count("offer")+5.)
        return max(-1.,min(1.,(.55*(.24-p)+.45*(prior-p))/.20))


def boost(v,a):
    p=v.seat
    if a.kind=="buy":return -.60
    if a.kind=="bank":
        give,take=a.args
        rate=bank_rate(v.board.ports,v.buildings,p,give)
        if rate>3:return 0.
        h=tuple(n-rate*(j==give)+(j==take) for j,n in enumerate(v.hand))
        return .88 if any(k in ("city","settlement") and w>=4 and
                    not covers(v.hand,COSTS[k]) and covers(h,COSTS[k])
                    for k,w in position_build_objectives(v.buildings,v.roads,p)) else .14
    if a.kind=="road":
        h=tuple(n-cost for n,cost in zip(v.hand,COSTS["road"]))
        # Buy less abstract tempo if the exact resource payment destroys
        # the sole otherwise funded expansion recipe.
        if any(k in ("city","settlement") and w>=4 and covers(v.hand,COSTS[k]) and
               not covers(h,COSTS[k]) for k,w in position_build_objectives(v.buildings,v.roads,p)):
            return -.22
        return .36
    return 0.


class MarketTurnoverBot(WinningOfferBot):
    def __init__(self,*args,offer,market_turnover):
        super().__init__(*args,offer=offer)
        self.market_turnover=market_turnover
        self.market=Turnover(self.tracker.seat)
        self.turnover_info=None

    def observe(self,v):
        super().observe(v)
        self.market.observe(v.events)

    def choose(self,v):
        self.turnover_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        history,w=self.market_turnover
        p=v.seat
        if (not w or lock or self.last_certificate or self.last_winning_quote or
            v.phase!="main" or v.offer is not None or active_seat(v)!=p or
            v.turn<16 or v.scores[p]>=7 or max(v.scores)>=8 or a.kind not in ("road","buy","bank","end")
            or any(x.kind in ("city","settlement") for x in v.actions)):
            return a
        observed=self.market.depression()
        if observed is None:return a
        signal=observed if history else .35
        ref=self.score(v,a)
        if ref>=100:return a
        root=boost(v,a)
        best,d=a,.06
        for x in v.actions:
            if x==a or x.kind not in ("road","buy","bank","end"):continue
            base=self.score(v,x)
            if base>=100 or base<ref-2.2:continue
            z=base-ref+w*signal*(boost(v,x)-root)
            if z>d:
                best,d=x,z
        self.turnover_info=(a,best,signal)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return MarketTurnoverBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        market_turnover=settings(model["market_turnover"]))
