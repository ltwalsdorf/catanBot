"""Stop attributing future blocks to this placement once a new seven arrives."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from planning_spend_frontier import draws,CAP,ZERO
from planning_trade_defense import active_seat
from planning_robber_clock import RobberClockBot,configure as read_clock,placement_options,policy as older
from planning_winning_offer import (WinningOfferBot,read_offer,read_commit,parameters,read_cards,
    read_counter,read_monopoly,read_premium,read_snake,read_defense)
from simulator import COSTS,covers


@lru_cache(maxsize=12288)
def attribution_hist(blocked,neutral,rolls):
    """Exact frozen-bank two-mode PMF: incumbent block until seven; neutral after.

    The next seven is distinguished from all other zero-paying rolls.
    Post-seven was prescribed the same process for every candidate tile,
    not a prediction of the actual robber, discards or stolen cards.
    """
    assert sum(x for _,x in blocked)==sum(x for _,x in neutral)==36
    initial=dict(blocked)
    initial[ZERO]=initial.get(ZERO,0)-6
    assert initial[ZERO]>=0
    ordinary=tuple((h,w) for h,w in initial.items() if w)
    credited={ZERO:1}
    shared={}
    def add(a,b):return tuple(min(c,x+y) for c,x,y in zip(CAP,a,b))
    for _ in range(rolls):
        next_credited=Counter()
        next_shared=Counter()
        for a,weight in credited.items():
            next_shared[a]+=6*weight
            for b,p in ordinary:
                next_credited[add(a,b)]+=p*weight
        for a,weight in shared.items():
            for b,p in neutral:
                next_shared[add(a,b)]+=p*weight
        credited,shared=next_credited,next_shared
    out=Counter(credited);out.update(shared)
    den=36**rolls
    return tuple((h,n/den) for h,n in sorted(out.items()))


@lru_cache(maxsize=32768)
def hazard_access(blocked,neutral,rolls,hand,goals,dev):
    recipes=tuple(COSTS[k] for k in goals)
    if not recipes and not dev:return 0.,0.
    point=buy=0.
    for delta,mass in attribution_hist(blocked,neutral,rolls):
        cards=tuple(a+b for a,b in zip(hand,delta))
        point+=mass*any(covers(cards,cost) for cost in recipes)
        buy+=mass*bool(dev and covers(cards,COSTS["buy"]))
    return point,buy


def configure(d):
    if not isinstance(d,dict) or set(d)!={"clock","continuation"} or d["continuation"] not in ("stop","open"):
        raise ValueError("Invalid hazard-aware robber clock")
    return read_clock(d["clock"]),d["continuation"]


class HazardClockBot(RobberClockBot):
    def __init__(self,*args,offer,hazard):
        clock,self.continuation=hazard
        super().__init__(*args,offer=offer,clock=clock)

    def choose(self,v):
        self.last_robber_clock=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and
                       self.cert_queue[0] in v.actions and v.offer is None)
        a=WinningOfferBot.choose(self,v)
        if (v.phase!="robber" or active_seat(v)!=v.seat or protected or self.last_certificate
                or self.last_winning_quote or a.kind!="robber"):
            return a
        common={s:draws(v.board,v.buildings,v.bank,s,-1) if self.continuation=="open"
                else ((ZERO,36),) for s in range(4)}
        def model(_v,s,hist,rolls,hand,goals,dev):
            return hazard_access(hist,common[s],rolls,hand,goals,dev)
        options=placement_options(self,v,a,self.robber_pre_roll,income_access=model)
        if not options:return a
        old=next(score for b,score,_,_ in options if b==a)
        b,score,own,denial=max(options,key=lambda q:(q[1],q[0]==a))
        if score-old<=self.robber_clock.threshold:return a
        self.last_robber_clock=(a,b,score-old,own,denial,self.robber_pre_roll)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-robber-clock-hazard-v1":return older(seed,seat,cfg)
    return HazardClockBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),hazard=configure(cfg["robber_clock_hazard"]))
