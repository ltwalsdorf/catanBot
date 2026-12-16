"""Spend before a seven when it protects actual build options, not just card count."""
from functools import lru_cache
from math import isfinite

from planning_liquidity_option import PIPS, pay, production_claims
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import change
from simulator import Action, COSTS, bank_rate, bundle, covers
from weighted_bot import build_objectives, hand_progress

ARCH="planning-project-insurance-v1"
KINDS=("bank","road","buy","end")


def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"depth","aversion","floor","scope"}:
        raise ValueError("Invalid development insurance settings")
    d,w,f,s=(cfg[k] for k in ("depth","aversion","floor","scope"))
    if (type(d) is not int or d not in (1,2,3) or any(type(x) not in (int,float) or not isfinite(x) for x in (w,f))
            or not 0<=w<=7 or not 0<=f<=.6 or s not in ("all","keep-build","no-bank")):
        raise ValueError("Invalid project insurance bounds")
    return d,w,f,s


@lru_cache(maxsize=65536)
def retained(hand,goals):
    """Best possible objective progress after a legal half-discard.

    All project resource requirements are at most three. For each project we
    can keep up to the smaller of the retention budget and its current useful
    cards; maximizing that overlap never conflicts with maximizing capped
    inventory credit. Maximize over objectives only after applying the rule.
    """
    if sum(hand)<=7:
        return hand_progress(hand,goals)
    keep=(sum(hand)+1)//2
    best=0.
    for k,w in goals:
        costs=COSTS[k]
        overlap=min(keep,sum(min(h,c) for h,c in zip(hand,costs)))
        best=max(best,w/(1+sum(costs)-overlap)**2)
    return best+.12*min(keep,sum(min(n,3) for n in hand))


@lru_cache(maxsize=65536)
def projected_loss(table,bank,hand,goals,depth):
    immediate=(hand_progress(hand,goals)-retained(hand,goals))/6
    if depth==1:
        return immediate
    after=0.
    for i,(claim,pips) in enumerate(zip(table,PIPS)):
        if i==5:continue
        gain,stock=pay(claim,bank)
        h=tuple(a+b for a,b in zip(hand,gain))
        after+=pips*projected_loss(table,stock,h,goals,depth-1)/36
    return immediate+after


def spend(v,a):
    if a.kind=="end":
        return v.hand,v.bank
    if a.kind=="bank":
        out,take=a.args
        g=bundle([out]*bank_rate(v.board.ports,v.buildings,v.seat,out))
        t=bundle([take])
    else:
        g,t=COSTS[a.kind],(0,)*5
    return change(v.hand,g,t),change(v.bank,t,g)


def comparison(bot,v,anchor,settings,pending=False):
    depth,weight,floor,scope=settings
    p=v.seat
    if (pending or bot.last_certificate or bot.last_winning_quote or not weight or v.offer is not None or
        v.phase!="main" or active_seat(v)!=p or v.scores[p]>=8 or max(v.scores)>=9 or
        not 7<=sum(v.hand)<=15 or anchor.kind not in KINDS or
        (scope=="no-bank" and anchor.kind=="bank")):
        return ()
    # Don't spend cards from an immediately legal point build.
    if any(a.kind in ("city","settlement") for a in v.actions):
        return ()
    goals=tuple((k,w) for k,w in build_objectives(v) if k in ("city","settlement") and w>=4)
    if not goals:
        return ()
    candidates={}
    rank=bot.score(v,anchor)
    if rank>=100:
        return ()
    for a in v.actions:
        if a==anchor or a.kind not in KINDS or (scope=="no-bank" and a.kind=="bank"):
            continue
        score=bot.score(v,a)
        if not rank-2.4<=score<100:
            continue
        group=a.kind if a.kind!="bank" else (a.kind,a.args[1])
        if group not in candidates or score>candidates[group][0]:
            candidates[group]=(score,a)
    if not candidates:
        return ()
    table=production_claims(v.board,v.buildings,v.robber,p)
    old,old_bank=spend(v,anchor)
    old_value=hand_progress(old,goals)
    starting_value=hand_progress(v.hand,goals)
    old_loss=projected_loss(table,old_bank,old,goals,depth)
    rows=[]
    for score,a in candidates.values():
        h,b=spend(v,a)
        value=hand_progress(h,goals)
        if (scope=="keep-build" and value<max(old_value,starting_value)-.22) or                 any(covers(old,COSTS[k]) and not covers(h,COSTS[k]) for k,_ in goals):
            continue
        loss=projected_loss(table,b,h,goals,depth)
        advantage=old_loss-loss
        gain=(score-rank) + weight*advantage + .45*(value-old_value)
        if advantage>.025 and gain>floor:
            rows.append((a,gain,advantage,value-old_value))
    return tuple(rows)


class ProjectInsuranceBot(WinningOfferBot):
    def __init__(self,*args,offer,insurance):
        super().__init__(*args,offer=offer)
        self.insurance=insurance
        self.last_insurance=()
        self.insurance_changes=0
        self.insurance_queries=0
        self.shadow_off=False

    def choose(self,v):
        self.last_insurance=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.shadow_off:
            return a
        rows=comparison(self,v,a,self.insurance,protected)
        if not rows:
            return a
        self.insurance_queries+=1
        b=max(rows,key=lambda row:row[1])
        self.insurance_changes+=1
        self.last_insurance=(a,*b)
        return b[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return ProjectInsuranceBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),insurance=configure(cfg["project_insurance"]))
