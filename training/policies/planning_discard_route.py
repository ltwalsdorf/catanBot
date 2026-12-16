"""Preserve feasible compound construction recipes when discarding on seven."""
from math import isfinite
from planning_discard_horizon import draws
from planning_road_frontier import reachable
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake, read_cards,
    read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import discard_choices
from simulator import Action, COSTS, bank_rate
from weighted_bot import build_deficit, position_build_objectives

ARCH="planning-discard-route-v1"

def settings(c):
    if not isinstance(c,dict) or set(c)!={"geometry","weight"} or type(c["geometry"]) is not bool:
        raise ValueError("Invalid discard route config")
    w=c["weight"]
    if type(w) not in (float,int) or not isfinite(w) or not 0<=w<=4:
        raise ValueError("Invalid route value")
    return c["geometry"],w

def combined(*ks):
    return tuple(map(sum,zip(*(COSTS[k] for k in ks))))

def menu(v,geometry):
    b,r,s=v.buildings,v.roads,v.seat
    options=position_build_objectives(b,r,s)
    single=[(COSTS[k],w) for k,w in options if
            (k!="settlement" or w>=4) and (k!="buy" or v.development_remaining)]
    profile=dict(options)
    depth={d for _,d in reachable(b,r,s,2)} if geometry else {1}
    compound=[]
    if "settlement" in profile:
        # In the control a road is always presumed to buy an expansion option.
        # In the treatment, require a currently feasible graph path and road pieces.
        if 0 not in depth and profile["settlement"]<4:
            for d in (1,2):
                if d in depth and 15-r.count(s)>=d:
                    compound.append((combined(*(["road"]*d),"settlement"),4.0/(1+.35*d)))
    if "city" in profile:
        if b.count((s,2))<=2 and b.count((s,1))>=2:
            compound.append((combined("city","city"),4.3))
        if profile.get("settlement",0)>=4:
            compound.append((combined("city","settlement"),4.5))
    return tuple(single),tuple(compound)

def progress(hand,cost,stock,ports,compound):
    missing=build_deficit(hand,cost)
    if missing==1 and any(h<c and n for h,c,n in zip(hand,cost,stock)) and any(
            h-c>=r for h,c,r in zip(hand,cost,ports)):
        return .78
    return 1/(1+(.72 if compound else 1)*missing)**2

def select(v,anchor,geometry,weight):
    if not 8<=sum(v.hand)<=20:return anchor,False
    single,compound=menu(v,geometry)
    if not compound or not single:return anchor,False
    ports=tuple(bank_rate(v.board.ports,v.buildings,v.seat,i) for i in range(5))
    delay=(v.seat-v.turn%4)%4
    # One imminent roll only, with seven treated as no production. Robber moves,
    # rivals' builds, and random theft are not forecast by either arm.
    def traits(d):
        h=tuple(x-y for x,y in zip(v.hand,d))
        bank=tuple(x+y for x,y in zip(v.bank,d))
        def value(after):
            return max(w*progress(after,c,bank,ports,False) for c,w in single)
        return value(h),h,bank
    base,h,b=traits(anchor.args)
    rows=sorted(((traits(d),d) for d in discard_choices(v.hand,sum(v.hand)//2) if d!=anchor.args),
                key=lambda z:(z[0][0],z[1]),reverse=True)[:12]
    def score(item):
        u,h,b=item
        c=max(w*progress(h,c,b,ports,True) for c,w in compound)
        if not delay:return u+weight*c
        nxt=0.
        for inc,n in draws(v.board,v.buildings,b,v.seat,v.robber):
            g=tuple(x+y for x,y in zip(h,inc))
            nxt+=n/36*max(w*progress(g,c,b,ports,True) for c,w in compound)
        return u+weight*(.35*c+.65*nxt)
    a=max(((score(z),d) for z,d in rows if z[0]>=base-.65),default=(float("-inf"),()))
    return (Action("discard",a[1]) if a[0]>score((base,h,b))+.075 else anchor),True

class DiscardRouteBot(WinningOfferBot):
    def __init__(self,*args,offer,discard_route):
        super().__init__(*args,offer=offer)
        self.discard_route=discard_route
        self.evaluations=0
        self.edits=0

    def choose(self,v):
        protected=bool(self.cert_queue)
        a=super().choose(v)
        if (protected or self.last_certificate or self.last_winning_quote or v.phase!="discard"
                or a.kind!="discard" or len(a.args)!=5 or not self.discard_route[1] or v.scores[v.seat]>=9):
            return a
        b,supported=select(v,a,*self.discard_route)
        self.evaluations+=supported
        self.edits+=b!=a
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return DiscardRouteBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),discard_route=settings(c["discard_route"]))
