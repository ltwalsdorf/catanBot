"""Value road destinations by the financing option earned after building a port settlement."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from board import EDGES,settlement_site_open
from planning_payout_race import payouts
from planning_certified_finish import award_after
from planning_settlement_port_use import ready,dist
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate,covers

ARCH="planning-road-port-option-v1"


def settings(c):
    if type(c) is not dict or set(c)!={"unlock","weight"}:
        raise ValueError("Invalid road port checkpoint")
    u,w=c["unlock"],c["weight"]
    if type(u) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid road port weight")
    return u,w


@lru_cache(maxsize=8192)
def future(board,b,bank,robber,p,hand,rates,can_buy):
    hist=Counter()
    for n,row in enumerate(payouts(board,b,bank,robber),2):
        hist[row[p]]+=6-abs(7-n)
    goals=((COSTS["city"],1.),)+(((COSTS["buy"],.52),) if can_buy else ())
    stock=tuple(x>0 for x in bank)
    return sum(m*ready(h,goals,rates,stock) for h,m in dist(hand,tuple(sorted(hist.items())),(4,4,5,6,7)))


def new_sites(v,a):
    occupied={j for e,q in enumerate(v.roads) if q==v.seat for j in EDGES[e]}
    return [j for j in EDGES[a.args[0]] if j not in occupied and settlement_site_open(v.buildings,j)]


def investment(v,site,unlock,old):
    p=v.seat
    b=v.buildings[:site]+((p,1),)+v.buildings[site+1:]
    acquired=tuple(bank_rate(v.board.ports,b,p,r) for r in range(5))
    h=tuple(n-c for n,c in zip(v.hand,COSTS['road']))
    stock=tuple(n+c for n,c in zip(v.bank,COSTS['road']))
    sources=((h,stock,1.),)
    if not covers(h,COSTS["settlement"]):
        # Delay scenario: see one roll and hold the network fixed. Ignore
        # the seven, subsequent actions, trades and resource theft.
        sources=tuple((tuple(a+x for a,x in zip(h,paid[p])),
            tuple(n-sum(pay[r] for pay in paid) for r,n in enumerate(stock)),.66*(6-abs(7-n))/36.)
            for n,paid in enumerate(payouts(v.board,v.buildings,stock,v.robber),2) if n!=7)
    total=success=0.
    for hand,bank,m in sources:
        cost=COSTS["settlement"]
        if not covers(hand,cost):continue
        after=tuple(n-c for n,c in zip(hand,cost))
        bank_after=tuple(n+c for n,c in zip(bank,cost))
        success+=m
        total+=m*future(v.board,b,bank_after,v.robber,p,after,
                        acquired if unlock else old,bool(v.development_remaining))
    return success,total,acquired


class RoadPortOptionBot(WinningOfferBot):
    def __init__(self,*args,offer,road_port_option):
        super().__init__(*args,offer=offer)
        self.road_port_option=road_port_option
        self.road_port_info=None

    def choose(self,v):
        self.road_port_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        enabled,w=self.road_port_option
        p=v.seat
        if (not w or lock or self.last_certificate or self.last_winning_quote or v.phase!="main"
            or v.offer is not None or a.kind!="road" or v.scores[p]>=8 or max(v.scores)>=9
            or v.buildings.count((p,1))>=5 or any(x.kind in ("city","settlement") for x in v.actions)):
            return a
        base=self.score(v,a)
        if base>=100:return a
        pool=[(a,base)]+[(x,z) for x in v.actions if x.kind=="road" and x!=a
                         and base-2.25<=(z:=self.score(v,x))<100]
        if len(pool)<2:return a
        old=tuple(bank_rate(v.board.ports,v.buildings,p,r) for r in range(5))
        sites={x:new_sites(v,x) for x,_ in pool}
        premium={j for u,z,k in v.board.ports for j in (u,z)
                 if any((k is None and r>3) or (k==i and r>2) for i,r in enumerate(old))}
        if not any(premium.intersection(q) for q in sites.values()):return a
        def score(x):
            return max((investment(v,j,enabled,old) for j in sites[x]),
                       key=lambda t:.55*t[0]+t[1],default=(0.,0.,old))
        ref=score(a)
        best,d=a,.035
        holder=None
        for x,z in pool[1:]:
            q=score(x)
            gain=.55*(q[0]-ref[0])+q[1]-ref[1]
            t=z-base+w*gain
            if gain<=0 or t<=d:continue
            def award(x):
                e=x.args[0]
                return award_after(v.buildings,v.roads[:e]+(p,)+v.roads[e+1:],v.road_award)
            if holder is None:holder=(award(a),)
            if award(x)!=holder[0]:continue
            best,d=x,t
        self.road_port_info=(a,best,ref[0],ref[1])
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return RoadPortOptionBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        road_port_option=settings(model["road_port_option"]))
