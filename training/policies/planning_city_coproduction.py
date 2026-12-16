"""Choose which city to upgrade by four-roll recipe readiness after paying for it."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import isfinite,prod

from planning_certified_finish import advance,initial
from planning_payout_race import payouts
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS
from weighted_bot import position_build_objectives

ARCH="planning-city-coproduction-v1"


def settings(cfg):
    mode,w=cfg["joint"],cfg["weight"]
    if type(mode) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid city co-production settings")
    return mode,w


def advance_mass(distribution,draws,caps):
    next_=defaultdict(float)
    for h,p in distribution.items():
        for draw,w in draws:
            n=tuple(min(m,x+y) for x,y,m in zip(h,draw,caps))
            next_[n]+=p*w/36
    return next_


@lru_cache(maxsize=8192)
def readiness(hand,draws,goals,joint,rolls=4):
    if not goals:return 0.
    caps=tuple(max(c[r] for c,_ in goals) for r in range(5))
    start=tuple(min(x,y) for x,y in zip(hand,caps))
    if joint:
        d={start:1.}
        for _ in range(rolls):d=advance_mass(d,draws,caps)
        outcomes=d.items()
    else:
        marg=[]
        for r,c in enumerate(caps):
            dist={start[r]:1.}
            counts=defaultdict(int)
            for dx,w in draws:counts[dx[r]]+=w
            for _ in range(rolls):
                new=defaultdict(float)
                for h,p in dist.items():
                    for q,w in counts.items():new[min(c,h+q)]+=p*w/36
                dist=new
            marg.append(dist.items())
        outcomes=((tuple(h for h,_ in combo),prod(p for _,p in combo)) for combo in product(*marg))
    return sum(p*max(w/(1+sum(max(0,x-y) for x,y in zip(cost,h)))**2 for cost,w in goals)
               for h,p in outcomes)


def forecast(v,move,joint):
    s=advance(initial(v),v.seat,v.board,move)
    p=v.seat
    weights={"city":1.,"settlement":.94,"buy":.50}
    goals=tuple((COSTS[k],weights[k]) for k,w in position_build_objectives(s.buildings,s.roads,p)
                if k in weights and (k!="settlement" or w>=4) and (k!="buy" or v.development_remaining))
    # The frozen current robber blocks its hex; a seven produces zero.
    # The bank is matched across placements, with current shortage enforced
    # for each single roll. No claim about repair, trade, or spending in-roll.
    grouped=defaultdict(int)
    for n,row in enumerate(payouts(v.board,s.buildings,s.bank,v.robber),2):
        grouped[row[p]]+=6-abs(7-n)
    return readiness(s.hand,tuple(sorted(grouped.items())),goals,joint)


class CityCoproductionBot(WinningOfferBot):
    def __init__(self,*args,offer,city_coproduction):
        super().__init__(*args,offer=offer)
        self.city_coproduction=city_coproduction
        self.city_info=None

    def choose(self,v):
        self.city_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        joint,w=self.city_coproduction
        if (not w or locked or self.last_certificate or self.last_winning_quote or
            v.phase!="main" or v.offer is not None or a.kind!="city" or v.scores[v.seat]>=8):
            return a
        opts=[x for x in v.actions if x.kind=="city"]
        if len(opts)<2:return a
        score=self.score(v,a)
        if score>=100:return a
        opts=[(x,z) for x in opts if x!=a and score-3<=(z:=self.score(v,x))<100]
        if not opts:return a
        root=forecast(v,a,joint)
        best,d=a,.025
        for x,z in opts:
            benefit=forecast(v,x,joint)-root
            if benefit>0 and z-score+w*benefit>d:
                best,d=x,z-score+w*benefit
        self.city_info=(a,best)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return CityCoproductionBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        city_coproduction=settings(model["city_coproduction"]))
