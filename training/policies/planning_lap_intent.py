"""Carry a concrete build intent through the intervening table turns."""
from dataclasses import replace
from math import isfinite
from board import TOUCHES
from planning_certified_finish import initial,steps
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit

ARCH="planning-lap-intent-v1"
END=Action("end")
CANDIDATES=("city","settlement","buy","road","bank","end")


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"mode","weight","margin"}:
        raise ValueError("Invalid lap intent checkpoint")
    m,w,e=(raw[k] for k in ("mode","weight","margin"))
    if m not in ("persistent","snapshot") or any(type(x) not in (int,float) or not isfinite(x) for x in (w,e)) or not 0<=w<=5 or not 0<=e<=1:
        raise ValueError("Invalid lap intent ranges")
    return m,w,e


def legal_targets(v):
    stocked=replace(initial(v),hand=(4,4,4,4,4))
    return tuple(a for a in steps(stocked,v.seat,v.board,bank=False) if a.kind in ("city","settlement"))


def plan(v,sites):
    rates=production(v.board,v.buildings,v.robber)[v.seat]
    def value(a):
        need=COSTS[a.kind]
        gaps=tuple(max(0,n-h) for n,h in zip(need,v.hand))
        wait=sum(g/(.13+rates[i]) for i,g in enumerate(gaps))
        pips=sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[a.args[0]]
                 if v.board.numbers[t] and t!=v.robber)
        # Prefer a viable economy-producing point; production is public and
        # never uses future dice or the other players' hidden holdings.
        return (1.0+.055*pips+.07*(a.kind=="settlement"))/(1+.22*wait)
    return max(sites,key=value,default=None)


def after_hand(v,a):
    if a.kind=="bank":
        g,r=a.args
        return change(v.hand,bundle([g]*bank_rate(v.board.ports,v.buildings,v.seat,g)),bundle([r]))
    return change(v.hand,COSTS[a.kind]) if a.kind in COSTS else v.hand


def credit(v,a,target):
    if a==target:
        return 1.18
    if a.kind in ("settlement","city"):
        return 1.
    need=COSTS[target.kind]
    return 1/(1+build_deficit(after_hand(v,a),need))


def pick(bot,v,anchor,target):
    mode,w,margin=bot.intent
    # Never override an immediately available point with a speculative move
    # or act on a target that the board no longer allows.
    choices=tuple(a for a in v.actions if a.kind in CANDIDATES and
                  (anchor.kind not in ("city","settlement") or a.kind in ("city","settlement")))
    if anchor not in choices or len(choices)<2:return anchor
    base=bot.score(v,anchor)
    anchor_credit=credit(v,anchor,target)
    highest=(margin,anchor)
    for a in choices:
        if a==anchor:continue
        new_credit=credit(v,a,target)
        if new_credit<=anchor_credit:continue
        if a.kind=="bank" and build_deficit(after_hand(v,a),COSTS[target.kind])>=build_deficit(v.hand,COSTS[target.kind]):
            continue
        gain=bot.score(v,a)-base+w*(new_credit-anchor_credit)
        if gain>highest[0]:
            highest=gain,a
    return highest[1]


class LapIntentBot(WinningOfferBot):
    def __init__(self,*args,offer,intent):
        super().__init__(*args,offer=offer)
        self.intent=intent
        self.lap=None
        self.intent_off=False
        self.intent_info=None
        self.edited_turn=None

    def choose(self,v):
        locked=bool(self.cert_queue and v.turn==self.cert_turn and self.cert_queue[0] in v.actions)
        anchor=super().choose(v)
        self.intent_info=None
        if (self.intent_off or locked or self.last_certificate or self.last_winning_quote or
            v.turn<8 or max(v.scores)>=9 or v.phase!="main" or v.offer is not None or
            v.seat!=active_seat(v) or anchor.kind not in CANDIDATES):
            return anchor
        if self.edited_turn==v.turn and anchor!=END:
            return anchor
        sites=legal_targets(v)
        snapshot=plan(v,sites)
        old=None
        if self.lap is not None and self.lap[0]+4==v.turn and self.lap[1] in sites:
            old=self.lap[1]
            if build_deficit(v.hand,COSTS[old.kind])>self.lap[2]+1:
                old=None
        target=(old or snapshot) if self.intent[0]=="persistent" else snapshot
        picked=pick(self,v,anchor,target) if target is not None and self.edited_turn!=v.turn else anchor
        self.intent_info=(anchor,picked,target,snapshot,old)
        if picked!=anchor:
            self.edited_turn=v.turn
        if picked==END:
            self.lap=(v.turn,snapshot,build_deficit(v.hand,COSTS[snapshot.kind])) if snapshot else None
        return picked


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return LapIntentBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),intent=settings(cfg["lap_intent"]))
