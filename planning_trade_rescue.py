"""Recover otherwise rejected trades only when they fund an accessible point."""
from dataclasses import replace
from math import isfinite
from planning_certified_finish import initial,steps
from planning_trade_defense import active_seat,payer_bundles
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,covers

ARCH="planning-trade-rescue-v1"
REJECT=Action("reject")
ACCEPT=Action("accept")
CONFIRM=Action("confirm")
CANCEL=Action("cancel")
SCOPES=("confirm","next","two")
RISK=("city","settlement","buy")


def config(x):
    if not isinstance(x,dict) or set(x)!={"scope","risk","minimum_gain","positive_only"}:
        raise ValueError("Invalid rescue model")
    s,r,g,p=(x[k] for k in ("scope","risk","minimum_gain","positive_only"))
    if s not in SCOPES or type(r) not in (int,float) or not isfinite(r) or not 0<=r<=1 or type(g) not in (int,float) or not isfinite(g) or not 0<=g<=9 or type(p) is not bool:
        raise ValueError("Invalid rescue settings")
    return s,r,g,p


def sites(v,seat):
    state=replace(initial(v),hand=(4,4,4,4,4))
    return tuple(a for a in steps(state,seat,v.board,bank=False) if a.kind in RISK[:2])


def grants(hand,after,goals):
    return tuple(k for k in goals if covers(after,COSTS[k]) and not covers(hand,COSTS[k]))


def proposal(bot,v,a):
    if (v.offer is None or v.phase!="main" or not 8<=v.turn or max(v.scores)>=9 or
        bot.last_certificate or bot.last_winning_quote):
        return ()
    p,active=v.seat,active_seat(v)
    scope,risk_limit,min_gain,positive=bot.rescue
    offset=(p-active)%4
    if a==CANCEL and CONFIRM in v.actions and offset==0:
        alt=CONFIRM
    elif a==REJECT and ACCEPT in v.actions and scope!="confirm" and 1<=offset<=(1 if scope=="next" else 2):
        alt=ACCEPT
    else:
        return ()
    q,give,take=payer_bundles(v.offer,p)
    profit=sum(take)-sum(give)
    if profit<int(positive) or v.scores[q]>=8 or not covers(v.hand,give):
        return ()
    h=change(v.hand,give,take)
    possible=sites(v,p)
    own=tuple(k for k in RISK[:2] if any(x.kind==k for x in possible))
    if not own or any(covers(v.hand,COSTS[k]) for k in own):
        return ()
    enabled=grants(v.hand,h,own)
    if not enabled:
        return ()
    best=max((x for x in possible if x.kind in enabled),key=lambda x:bot.score(v,x))
    own_value=bot.own_value(v,q,give,take)
    if own_value< -min_gain:
        return ()
    rival=tuple(k for k in RISK[:2] if any(x.kind==k for x in sites(v,q)))
    if v.development_remaining:
        rival+=("buy",)
    payable=[(rh,w) for rh,w in bot.beliefs(q).items() if covers(rh,take)]
    total=sum(w for _,w in payable)
    if not total:
        return ()
    unsafe=0.
    for rh,w in payable:
        p2=change(rh,take,give)
        got=grants(rh,p2,rival)
        unsafe+=w*(1. if any(k!="buy" for k in got) else .32 if got else 0.)
    if unsafe/total>risk_limit:
        return ()
    # This is a conditional build certificate, not a claim that the maker
    # confirms or that our next roll leaves the build funded.
    return alt,best,offset,unsafe/total,own_value,profit


class TradeRescueBot(WinningOfferBot):
    def __init__(self,*args,offer,rescue):
        super().__init__(*args,offer=offer)
        self.rescue=rescue
        self.rescue_off=False
        self.last_rescue=()

    def choose(self,v):
        lock=bool(self.cert_queue and v.turn==self.cert_turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.last_rescue=()
        if not self.rescue_off and not lock and a in (REJECT,CANCEL):
            row=proposal(self,v,a)
            if row:
                self.last_rescue=(a,*row)
                return row[0]
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return TradeRescueBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),rescue=config(cfg["trade_rescue"]))
