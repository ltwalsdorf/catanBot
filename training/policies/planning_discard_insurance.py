"""Keep discard bundles whose next project survives a plausible robber theft."""
from math import exp, isfinite
from board import TILES
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import discard_choices
from simulator import COSTS, Action, bank_rate
from weighted_bot import position_build_objectives, build_deficit

ARCH = "planning-discard-insurance-v1"
MODES = ("targeted", "uniform")


def steal_risk(v, *, mode):
    """Public proxy across legal tile/victim pairs, including no-theft moves."""
    active = v.turn % 4
    total = focal = 0.
    for t, corners in enumerate(TILES):
        if t == v.robber:
            continue
        levels = [0] * 4
        for i in corners:
            if (b := v.buildings[i]) is not None:
                levels[b[0]] += b[1]
        victims = [q for q in range(4) if q != active and levels[q] and v.hand_sizes[q]]
        pip = 6 - abs(7 - v.board.numbers[t]) if v.board.numbers[t] else 0
        block = pip / 5. * (sum(levels) - 3 * levels[active])
        for q in victims or (None,):
            lead = .24 * v.scores[q] if q is not None else -1.2
            weight = exp(.75*block + lead) if mode == "targeted" else 1.
            total += weight
            if q == v.seat:
                focal += weight
    return focal / total if total else 0.


def project(hand, bank, rates, goals):
    worth = []
    for k,w in goals:
        cost = COSTS[k]
        gap = build_deficit(hand, cost)
        score = w / (1. + gap)**2
        if gap == 1 and any(h < c and n for h,c,n in zip(hand,cost,bank)) and any(
                h-c >= r for h,c,r in zip(hand,cost,rates)):
            score = .78*w
        worth.append(score)
    return max(worth,default=0.) + .14*sum(worth) + .055*sum(min(3,n) for n in hand)


def after_theft(hand, bank, rates, goals):
    total = sum(hand)
    if not total:
        return project(hand, bank, rates, goals)
    return sum(n * project(hand[:i] + (n-1,) + hand[i+1:], bank, rates, goals)
               for i,n in enumerate(hand) if n) / total


def options(bot, v, anchor, *, locked, mode):
    if type(locked) is not bool or mode not in MODES:
        raise ValueError("Invalid lock or target mode")
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase != "discard"
            or anchor.kind != "discard" or len(anchor.args) != 5 or v.seat == v.turn % 4
            or not 8 <= sum(v.hand) <= 24):
        return ()
    risk = steal_risk(v, mode=mode)
    if not risk:
        return ()
    goals = tuple((k,w) for k,w in position_build_objectives(v.buildings,v.roads,v.seat)
                  if (k != "settlement" or w >= 4) and (k != "buy" or v.development_remaining))
    if not goals:
        return ()
    rates = tuple(bank_rate(v.board.ports, v.buildings, v.seat, r) for r in range(5))
    def details(d):
        h = tuple(x-y for x,y in zip(v.hand,d))
        b = tuple(x+y for x,y in zip(v.bank,d))
        return project(h,b,rates,goals),h,b
    root,hand,bank = details(anchor.args)
    before = after_theft(hand,bank,rates,goals)
    candidates = sorted(((details(d),d) for d in discard_choices(v.hand,sum(v.hand)//2) if d != anchor.args),
                        key=lambda x:(x[0][0],x[1]), reverse=True)[:12]
    result = []
    for (unhurt,h,b),d in candidates:
        gap = unhurt-root
        if gap < -1.05:
            continue
        resilience = risk * (after_theft(h,b,rates,goals)-before-gap)
        result.append((Action("discard",d),gap,resilience))
    return tuple(result)


def select(anchor, options, *, weight):
    row = max(options,key=lambda z:(z[1]+weight*z[2],z[0].args),default=None)
    if row is None:
        return anchor,0.,0.
    a,gap,gain = row
    return (a if gap+weight*gain > .06 else anchor),gap,gain


def configure(x):
    if not isinstance(x,dict) or set(x)!={"mode","weight"}:
        raise ValueError("Invalid discard insurance fields")
    mode,weight=x["mode"],x["weight"]
    if mode not in MODES or type(weight) not in (float,int) or not isfinite(weight) or not 0<=weight<=2:
        raise ValueError("Invalid discard insurance values")
    return mode,weight


class DiscardInsuranceBot(WinningOfferBot):
    def __init__(self,*args,offer,discard_insurance):
        super().__init__(*args,offer=offer)
        self.discard_insurance=discard_insurance
        self.insurance_info=None

    def choose(self,view):
        self.insurance_info=None
        locked=bool(self.cert_queue)
        anchor=super().choose(view)
        mode,weight=self.discard_insurance
        if not weight:
            return anchor
        menu=options(self,view,anchor,locked=locked,mode=mode)
        revised,gap,gain=select(anchor,menu,weight=weight)
        if menu:
            self.insurance_info=anchor,revised,gap,gain
        return revised


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return DiscardInsuranceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),discard_insurance=configure(c["discard_insurance"]))
