"""Score close construction alternatives by two-roll recipe funding."""
from collections import Counter
from functools import lru_cache
from math import isfinite, prod

from board import TOUCHES
from planning_counteroffer import possible_builds
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS

ARCH = "planning-joint-income-v1"
MODES = ("joint", "marginal")


@lru_cache(maxsize=4096)
def two_rolls(board, buildings, robber, seat):
    """Static nominal production on two IID 2d6 rolls; robber fixed, no stock or discard."""
    payouts = [[0]*5 for _ in range(13)]
    for site, owner in enumerate(buildings):
        if owner is None or owner[0] != seat:
            continue
        for t in TOUCHES[site]:
            n, res = board.numbers[t], board.resources[t]
            if t != robber and res is not None:
                payouts[n][res] += owner[1]
    single = Counter()
    for n in range(2,13):
        single[tuple(payouts[n])] += 6-abs(7-n)
    joint = Counter()
    for a,f in single.items():
        for b,g in single.items():
            joint[tuple(x+y for x,y in zip(a,b))] += f*g
    return tuple(joint.items())


def funding(rows, needed):
    total = sum(w for _,w in rows)
    joint = sum(w for hand,w in rows if all(hand[i]>=n for i,n in needed))/total
    marginal = prod(sum(w for hand,w in rows if hand[i]>=n)/total for i,n in needed)
    return joint, marginal


def values(view, action, goals):
    z = action.args[0]
    level = 2 if action.kind == "city" else 1
    post = view.buildings[:z] + ((view.seat,level),) + view.buildings[z+1:]
    hand = tuple(x-y for x,y in zip(view.hand,COSTS[action.kind]))
    rows = two_rolls(view.board,post,view.robber,view.seat)
    joint = marginal = 0.
    for k,w in goals:
        needs = tuple((i,y-x) for i,(x,y) in enumerate(zip(hand,COSTS[k])) if x<y)
        a,b = funding(rows,needs)
        joint += w*a
        marginal += w*b
    return joint,marginal


def options(bot,v,anchor,*,locked,mode):
    if type(locked) is not bool or mode not in MODES:
        raise ValueError("Expected bool lock and joint or marginal mode")
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or v.offer is not None
            or anchor.kind not in ("city","settlement") or v.scores[v.seat]>=8):
        return ()
    alternatives=[a for a in v.actions if a.kind==anchor.kind and a!=anchor]
    if not alternatives:
        return ()
    base=bot.score(v,anchor)
    if base>=100:
        return ()
    near=[(a,bot.score(v,a)) for a in alternatives]
    near=[(a,s) for a,s in near if base-3.5<=s<100]
    if not near:
        return ()
    goals=[(k,1.) for k in possible_builds(v,v.seat)]
    if v.development_remaining:
        goals.append(("buy",.44))
    if not goals:
        return ()
    # Freeze the target recipes before choosing the build. This isolates production
    # effects; does not claim a particular future settlement site remains legal.
    ix=MODES.index(mode)
    total=sum(w for _,w in goals)
    orig=values(v,anchor,goals)[ix]/total
    return tuple((a,s-base,values(v,a,goals)[ix]/total-orig) for a,s in near)


def select(anchor,opts,*,weight):
    row=max(opts,key=lambda x:(x[1]+weight*x[2],x[0].args),default=None)
    if row is None:
        return anchor,0.,0.
    a,gap,delta=row
    return (a if gap+weight*delta>.035 else anchor),gap,delta


def configure(d):
    if not isinstance(d,dict) or set(d)!={"mode","weight"}:
        raise ValueError("Invalid joint income settings")
    m,w=d["mode"],d["weight"]
    if m not in MODES or type(w) not in (float,int) or not isfinite(w) or not 0<=w<=18:
        raise ValueError("Invalid joint income values")
    return m,w


class JointIncomeBot(WinningOfferBot):
    def __init__(self,*args,offer,joint_income):
        super().__init__(*args,offer=offer)
        self.joint_income=joint_income
        self.income_info=None

    def choose(self,v):
        self.income_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        m,w=self.joint_income
        if not w:
            return a
        menu=options(self,v,a,locked=locked,mode=m)
        x,g,d=select(a,menu,weight=w)
        if menu:
            self.income_info=a,x,g,d
        return x


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return JointIncomeBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),joint_income=configure(c["joint_income"]))
