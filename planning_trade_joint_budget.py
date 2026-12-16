"""Price legal trade terms without assigning one card to two planned projects."""
from functools import lru_cache
from itertools import combinations
from math import isfinite

from planning_counteroffer import possible_builds
from planning_winning_offer import (WinningOfferBot, parameters, policy as previous,
    read_cards, read_commit, read_counter, read_defense, read_monopoly, read_offer,
    read_premium, read_snake)
from simulator import COSTS,covers
from resource_tracker import change
from weighted_bot import build_deficit

ARCH="planning-trade-joint-budget-v1"
W={"settlement":1.11,"city":1.20,"buy":.67}


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"joint","weight"}:
        raise ValueError("Invalid trade budget fields")
    j,w=raw["joint"],raw["weight"]
    if type(j) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=2:
        raise ValueError("Invalid trade budget values")
    return j,w


def goals(v):
    p=v.seat
    kinds=tuple(possible_builds(v,p))
    if v.development_remaining:
        kinds+=("buy",)
    out=list(combinations(kinds,2))
    if v.development_remaining>=2:
        out.append(("buy","buy"))
    if "city" in kinds and v.buildings.count((p,1))>=2 and v.buildings.count((p,2))<=2:
        out.append(("city","city"))
    return kinds,tuple(out)


@lru_cache(maxsize=64)
def plans(pairs):
    return tuple((a,b,tuple(x+y for x,y in zip(COSTS[a],COSTS[b]))) for a,b in pairs)


@lru_cache(maxsize=55000)
def value(hand,pairs,joint):
    """Max discounted two-project portfolio with the same pair menu in both arms."""
    best=0.
    deficits={k:build_deficit(hand,COSTS[k]) for k in W}
    for a,b,cost in plans(pairs):
        gap=build_deficit(hand,cost) if joint else deficits[a]+deficits[b]
        best=max(best,(W[a]+W[b])/(1+.56*gap)**1.5)
    return best


class JointBudgetBot(WinningOfferBot):
    def __init__(self,*args,offer,trade_joint_budget):
        super().__init__(*args,offer=offer)
        self.trade_joint_budget=trade_joint_budget
        self._goal_view=None
        self._goal_plan=None
        self.budget_terms=0

    def choose(self,v):
        self._goal_view=None
        try:
            return super().choose(v)
        finally:
            self._goal_view=None

    def adjustment(self,v,give,take):
        joint,weight=self.trade_joint_budget
        if (not weight or v.phase!="main" or not 3<=v.scores[v.seat]<=7 or
                not covers(v.hand,give) or give==take):
            return 0.
        if self._goal_view is not v:
            self._goal_view=v
            self._goal_plan=goals(v)
        kinds,pairs=self._goal_plan
        if not pairs:return 0.
        h=change(v.hand,give,take)
        # Never add an incentive to spend a presently funded point recipe for
        # a hypothetical second project, nor penalize a newly funded point.
        if any(covers(v.hand,COSTS[k])!=covers(h,COSTS[k]) for k in kinds if k!="buy"):
            return 0.
        x=weight*(value(h,pairs,joint)-value(v.hand,pairs,joint))
        if x:self.budget_terms+=1
        return max(-.72,min(.72,x))

    def own_value(self,v,rival,give,take):
        return super().own_value(v,rival,give,take)+self.adjustment(v,give,take)

    def exchange_value(self,v,rival,give,take):
        return super().exchange_value(v,rival,give,take)+self.adjustment(v,give,take)


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:
        return previous(seed,seat,model)
    return JointBudgetBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        trade_joint_budget=settings(model["trade_joint_budget"]))
