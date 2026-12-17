"""Separate jointly funded recipes from independent resource forecasts."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import prod

from planning_cashflow import leaf
from planning_certified_finish import initial
from planning_payout_race import payouts
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,covers
from weighted_bot import position_build_objectives

ARCH="planning-copayout-funding-v1"
KINDS=frozenset(("road","bank","buy","end"))
WEIGHTS={"city":1.0,"settlement":.92,"buy":.48}


def settings(cfg):
    if type(cfg)!=dict or set(cfg)!={"mode"} or cfg["mode"] not in ("matched","joint"):
        raise ValueError("Invalid copayout settings")
    return cfg["mode"]


@lru_cache(maxsize=10000)
def histogram(board,buildings,bank,robber,seat):
    one=Counter()
    for n,rows in enumerate(payouts(board,buildings,bank,robber),2):
        one[rows[seat]]+=6-abs(7-n)
    two=Counter()
    for a,x in one.items():
        for b,y in one.items():
            two[tuple(p+q for p,q in zip(a,b))]+=x*y
    return tuple(sorted(one.items())),tuple(sorted(two.items()))


def maximum_reward(goals,threshold):
    """Expected max payoff of affordable recipes via intersections."""
    ids=tuple(sorted(goals,key=lambda x:x[1],reverse=True))
    total=0.
    for n in range(1,len(ids)+1):
        for bundle in combinations(ids,n):
            required=tuple(max(items) for items in zip(*(gap for gap,_ in bundle)))
            total+=(-1)**(n+1)*min(w for _,w in bundle)*threshold(required)
    return total


@lru_cache(maxsize=20000)
def funding(hand,goals,hist,mode):
    gaps=tuple((tuple(max(0,x-y) for x,y in zip(cost,hand)),w) for cost,w in goals)
    total=sum(w for _,w in hist)
    if mode=="matched":
        marginals=[]
        for i in range(5):
            marginal=Counter()
            for row,w in hist:
                marginal[row[i]]+=w
            marginals.append(tuple(marginal.items()))
        def probability(required):
            return prod(sum(w for x,w in marginal if x>=n)/total
                        for marginal,n in zip(marginals,required) if n)
    else:
        def probability(required):
            return sum(w for row,w in hist if covers(row,required))/total
    return maximum_reward(gaps,probability)


def grade(v,st,a,mode):
    deck=v.development_remaining-(a.kind=="buy")
    goals=tuple((COSTS[k],WEIGHTS[k]) for k,vv in position_build_objectives(st.buildings,st.roads,v.seat)
                if k in WEIGHTS and (k!="settlement" or vv>=4) and (k!="buy" or deck>0))
    if not goals:
        return 0.
    one,two=histogram(v.board,st.buildings,st.bank,v.robber,v.seat)
    return .65*funding(st.hand,goals,one,mode)+.35*funding(st.hand,goals,two,mode)


class CopayoutBot(WinningOfferBot):
    def __init__(self,*args,offer,mode):
        super().__init__(*args,offer=offer)
        self.mode=mode
        self.copayout_edits=0

    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        if (locked or self.last_certificate or self.last_winning_quote or v.phase!="main" or
            v.offer is not None or a.kind not in KINDS or max(v.scores)>=9 or not 3<=v.scores[v.seat]<=7 or
            any(c.kind in ("settlement","city") for c in v.actions)):
            return a
        base=self.score(v,a)
        if base>=100:
            return a
        menu=[]
        for c in v.actions:
            if c==a or c.kind not in KINDS:
                continue
            z=self.score(v,c)
            if z>=100:
                return a
            if z>=base-2:
                menu.append((c,z))
        if not menu:
            return a
        st=initial(v)
        ref=grade(v,leaf(v,st,a),a,self.mode)
        best=a
        gain=.12
        for c,z in sorted(menu,key=lambda row:-row[1])[:5]:
            delta=grade(v,leaf(v,st,c),c,self.mode)-ref
            new=z-base+1.85*delta
            if delta>.04 and new>gain:
                best,gain=c,new
        self.copayout_edits+=best!=a
        return best


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return CopayoutBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),mode=settings(c["copayout_funding"]))
