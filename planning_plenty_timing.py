"""Fit when to play Year of Plenty and which legal resources to take."""
from copy import deepcopy
from dataclasses import replace
from math import isfinite

from planning_certified_finish import initial, steps
from planning_point_route import parameters, read_snake, read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer
from planning_v2 import production
from planning_winning_offer import WinningOfferBot, policy as older
from resource_tracker import change
from simulator import COSTS, bank_rate, covers
from weighted_bot import build_deficit

ARCH="planning-plenty-timing-v1"
KINDS=("city","settlement","buy","road")
ORDINARY=("bank","road","city","settlement","buy","end")
FEATURES=("play_bias","hold_bias","swap_bundle","own_score","rival_score","early",
          "end_anchor","anchor_spends","choice_spends","new_city","new_settlement","new_buy","new_road",
          "delta_goal_gap","next_owned_seven","choice_low_production","choice_opens_bank",
          "choice_new_funded","bank_scarcity","repeat_resource","delta_anchor_score",
          "near_city_without_play","near_settlement_without_play","before_hand_size","after_hand_size")

def position(v):
    p=initial(v)
    sites={a.kind for a in steps(replace(p, hand=(19,)*5),v.seat,v.board,bank=False)}
    if v.development_remaining:sites.add("buy")
    return p,sites

def _signed(x):
    return max(-2.,min(2.,x))

def options(bot,v,anchor,previous_offer):
    """Only ordinary main turns; never bypass certified wins or another dev play."""
    if v.phase!="main" or v.offer or anchor.kind not in (*ORDINARY,"plenty"):
        return ()
    plentiful=[x for x in v.actions if x.kind=="plenty"]
    if not plentiful:return ()
    p,targets=position(v)
    h=v.hand;s=v.seat
    raw=production(v.board,v.buildings,v.robber)[s]
    weights=tuple(1/(1+6*x) for x in raw)
    opportunities=tuple(k for k in KINDS if k in targets)
    def gaps(cards):
        return tuple(build_deficit(cards,COSTS[k]) if k in targets else 6 for k in KINDS)
    before=gaps(h)
    def card_hand(a):
        if a.kind=="plenty":return change(h,take=a.args)
        if a.kind=="bank":
            give,take=a.args
            return tuple(n-(bank_rate(v.board.ports,v.buildings,s,give) if i==give else 0)+(i==take)
                         for i,n in enumerate(h))
        return change(h,give=COSTS[a.kind]) if a.kind in KINDS else h
    def attach(a,shadow=None):
        hold=a.kind!="plenty"
        alt=card_hand(a);g=gaps(alt)
        anchor_hand=card_hand(anchor);ag=gaps(anchor_hand)
        gains=tuple(float(x==0 and y>0) for x,y in zip(g,before))
        scarcity=sum(n*weights[i] for i,n in enumerate(a.args))/2 if not hold else 0.
        strain=sum(n/max(1,v.bank[i]) for i,n in enumerate(a.args))/2 if not hold else 0.
        ports=sum(alt[i]>=bank_rate(v.board.ports,v.buildings,s,i)>h[i] for i in range(5))
        feature=(float(not hold),float(hold),float(anchor.kind=="plenty" and not hold),
            v.scores[s]/10,max(v.scores[i] for i in range(4) if i!=s)/10,float(v.turn<=28),
            float(anchor.kind=="end"),float(anchor.kind in KINDS),float(a.kind in KINDS),
            *gains,(min(ag)-min(g))/4,float(sum(alt)>7),scarcity,min(2,ports)/2,
            (sum(x==0 for x in g)-sum(x==0 for x in ag))/4,strain,
            float(not hold and 2 in a.args),_signed((bot.score(v,a)-bot.score(v,anchor))/5),
            (5-min(before[0],5))/5,(5-min(before[1],5))/5,min(sum(h),15)/15,min(sum(alt),15)/15)
        return (a,feature,shadow)
    out=[attach(a) for a in plentiful if a!=anchor]
    if anchor.kind=="plenty":
        nxt=deepcopy(bot)
        nxt.last_offer=previous_offer
        cand=WinningOfferBot.choose(nxt,replace(v,actions=tuple(a for a in v.actions if a.kind!="plenty")))
        if cand in v.actions and cand.kind in ORDINARY and not nxt.last_certificate and not nxt.last_winning_quote:
            out.append(attach(cand,nxt.rng.getstate()))
    return tuple(out)

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor","mode"}:raise ValueError("Invalid Plenty checkpoint")
    w,f,m=(raw[k] for k in ("weights","floor","mode"))
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>8 for x in w)
        or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5 or m not in ("any","funded","selection")):
        raise ValueError("Invalid Plenty configuration")
    return tuple(w),float(f),m

class PlentyTimingBot(WinningOfferBot):
    def __init__(self,*args,offer,plenty):
        super().__init__(*args,offer=offer)
        self.route_weights,self.route_floor,self.mode=plenty
        self.timing_turn=-1
        self.last_plenty=()
        self.plenty_checks=0

    def choose(self,v):
        before=self.last_offer
        pending=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v)
        self.last_plenty=()
        if pending or self.last_certificate or self.last_winning_quote or self.timing_turn==v.turn:return a
        if self.mode=="selection" and a.kind!="plenty":return a
        opts=options(self,v,a,before)
        active=[(sum(w*z for w,z in zip(self.route_weights,f)),x,q) for x,f,q in opts
                if self.mode!="funded" or x.kind!="plenty" or any(f[9:13])]
        if not active:return a
        self.plenty_checks+=1
        val,x,q=max(active,key=lambda u:u[0])
        if val<=self.route_floor:return a
        self.timing_turn=v.turn
        self.last_offer=before
        if q is not None:self.rng.setstate(q)
        self.last_plenty=(a,x,val)
        return x

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return PlentyTimingBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),plenty=configure(cfg["plenty_timing"]))
