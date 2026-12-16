"""Value two jointly fundable points without opting out of a chosen spend."""
from dataclasses import replace
from functools import lru_cache
from math import isfinite
from board import INCIDENT,NEIGHBORS
from planning_certified_finish import initial
from planning_liquidity_option import lottery,production_claims
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit

ARCH="planning-funded-breadth-v1"
FAMILIES=("city","settlement","road","buy","bank")
POINTS=("city","settlement")
ZERO=(0,)*5


def config(d):
    if not isinstance(d,dict) or set(d)!={"mode","horizon","weight","margin"}:
        raise ValueError("Invalid funded breadth model")
    m,h,w,e=(d[k] for k in ("mode","horizon","weight","margin"))
    if (m not in ("single","joint") or type(h) is not int or h not in (1,2)
        or any(type(x) not in (int,float) or not isfinite(x) for x in (w,e)) or not 0<=w<=5 or not 0<=e<=1):
        raise ValueError("Invalid funded breadth ranges")
    return m,h,w,e


def after(state,v,a):
    b,r=state.buildings,state.roads
    if a.kind=="bank":
        i,j=a.args
        give=bundle([i]*bank_rate(v.board.ports,b,v.seat,i));take=bundle([j])
        return replace(state,hand=change(state.hand,give,take),bank=change(state.bank,take,give))
    if a.kind=="road":
        i,=a.args
        r=r[:i]+(v.seat,)+r[i+1:]
    if a.kind in POINTS:
        i,=a.args
        b=b[:i]+((v.seat,2 if a.kind=="city" else 1),)+b[i+1:]
    return replace(state,buildings=b,roads=r,hand=change(state.hand,COSTS[a.kind]),
                   bank=change(state.bank,take=COSTS[a.kind]))


@lru_cache(maxsize=8192)
def recipes(b,r,p):
    """A two-point bundle must map to mutually legal sequential placements."""
    open_city=b.count((p,1))
    cities=b.count((p,2))
    settle=tuple(i for i,x in enumerate(b) if x is None and all(b[j] is None for j in NEIGHBORS[i])
                 and any(r[e]==p for e in INCIDENT[i]))
    c,s=COSTS["city"],COSTS["settlement"]
    city=open_city>0 and cities<4
    settlement=bool(settle) and open_city<5
    ones=tuple(k for k,ok in ((c,city),(s,settlement)) if ok)
    doubles=[]
    if open_city>=2 and cities<=2:
        doubles.append(tuple(2*n for n in c))
    if open_city<=3 and any(x not in NEIGHBORS[y] for i,x in enumerate(settle) for y in settle[i+1:]):
        doubles.append(tuple(2*n for n in s))
    if cities<4 and settle and (city or settlement):
        # An upgrade opens a settlement piece at cap; a fresh settlement
        # also can itself be the city site when no previous town exists.
        doubles.append(tuple(x+y for x,y in zip(c,s)))
    return ones,tuple(doubles)


@lru_cache(maxsize=24576)
def outlook(hand,ones,pairs,dist,horizon,mode):
    single=joint=0.
    for draw,w in dist:
        h=tuple(x+y for x,y in zip(hand,draw))
        single+=w*max((1/(1+build_deficit(h,c)) for c in ones),default=0.)
        if mode=="joint":
            joint+=w*max((1/(1+build_deficit(h,c))**2 for c in pairs),default=0.)
    return (single+.85*joint)/(36**horizon)


def comparison(bot,v,anchor):
    mode,h,w,margin=bot.breadth
    if anchor.kind not in FAMILIES or anchor not in v.actions:
        return anchor,None
    base=bot.score(v,anchor)
    if base>=100:return anchor,None
    # Anchor is productive; never add End or use an unfunded branch. Protect
    # an available selected point from exchange for a probabilistic benefit.
    menu=[]
    for a in v.actions:
        if a.kind not in FAMILIES or (anchor.kind in POINTS and a.kind not in POINTS):
            continue
        s=base if a==anchor else bot.score(v,a)
        if s>=base-2.6 and s<100:menu.append((a,s))
    if len(menu)<2:return anchor,None
    def econ(a):
        x=after(initial(v),v,a)
        r1,r2=recipes(x.buildings,x.roads,v.seat)
        hist=lottery(production_claims(v.board,x.buildings,v.robber,v.seat),x.bank,h)
        return outlook(x.hand,r1,r2,hist,h,mode)
    ref=econ(anchor)
    options=[(s-base+w*(econ(a)-ref),a) for a,s in menu if a!=anchor]
    gain,a=max(options,key=lambda x:x[0])
    return (a if gain>margin else anchor),(len(menu),gain)


class FundedBreadthBot(WinningOfferBot):
    def __init__(self,*args,offer,breadth):
        super().__init__(*args,offer=offer)
        self.breadth=breadth
        self.breadth_off=False
        self.breadth_info=None
        self.edited=None

    def choose(self,v):
        locked=bool(self.cert_queue and v.turn==self.cert_turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.breadth_info=None
        if (self.breadth_off or locked or self.last_certificate or self.last_winning_quote or self.edited==v.turn or
            v.phase!="main" or v.offer is not None or v.turn<8 or max(v.scores)>=9 or v.seat!=active_seat(v)):
            return a
        selected,info=comparison(self,v,a)
        self.breadth_info=(a,selected,info)
        if selected!=a:self.edited=v.turn
        return selected


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return FundedBreadthBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),breadth=config(cfg["funded_breadth"]))
