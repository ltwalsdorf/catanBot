"""Rank paid settlement locations by the rival cuts they prevent."""
from math import isfinite

from board import EDGES,INCIDENT,NEIGHBORS,settlement_site_open
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,Game,available_road_sites,covers,longest_road

ARCH="planning-settlement-road-guard-v1"
DIRECT=COSTS["settlement"]
AFTER_ROAD=tuple(a+b for a,b in zip(DIRECT,COSTS["road"]))


def settings(c):
    if type(c) is not dict or set(c)!={"funded","weight"}:
        raise ValueError("Invalid settlement road guard fields")
    mode,w=c["funded"],c["weight"]
    if type(mode) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=8:
        raise ValueError("Invalid settlement road guard weight")
    return mode,w


def exposed(board,roads,p):
    """Publicly legal cuts after zero or one rival roads, ignoring hidden affordability."""
    sites=[i for i in range(len(board)) if settlement_site_open(board,i)
           and sum(roads[e]==p for e in INCIDENT[i])>=2]
    if not sites:return ()
    length=longest_road(board,roads,p)
    risks=[]
    for q in range(4):
        if q==p or board.count((q,1))>=5:continue
        paid_sites={i for e in available_road_sites(board,roads,q) for i in EDGES[e]}
        for i in sites:
            funded_cost=DIRECT if any(roads[e]==q for e in INCIDENT[i]) else AFTER_ROAD
            if funded_cost==AFTER_ROAD and i not in paid_sites:continue
            b=board[:i]+((q,1),)+board[i+1:]
            cut=length-longest_road(b,roads,p)
            if cut>0:risks.append((q,i,cut,funded_cost))
    return tuple(risks)


def removal(threats,site):
    """Settlement distance eliminates this site and all its neighbors for rivals."""
    taken={site,*NEIGHBORS[site]}
    # One opponent cannot execute all alternate cuts on the same horizon.
    return max((w for i,w in threats if i not in taken),default=0.)


def availability(beliefs,cost):
    mass=sum(beliefs.values())
    if mass<=0:return .20
    return sum(w*(1. if covers(h,cost) else
                .24 if sum(max(0,c-n) for n,c in zip(h,cost))==1 else 0.)
                for h,w in beliefs.items())/mass


class SettlementRoadGuardBot(WinningOfferBot):
    def __init__(self,*args,offer,settlement_road_guard):
        super().__init__(*args,offer=offer)
        self.settlement_road_guard=settlement_road_guard
        self.road_guard_info=None

    def choose(self,v):
        self.road_guard_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        funded,w=self.settlement_road_guard
        p=v.seat
        if (not w or lock or self.last_certificate or self.last_winning_quote or v.phase!="main"
            or v.offer is not None or a.kind!="settlement" or v.scores[p]>=8 or max(v.scores)>=9):
            return a
        base=self.score(v,a)
        if base>=100:return a
        alternatives=[(x,s) for x in v.actions if x.kind=="settlement" and x!=a
                      and base-2.4<=(s:=self.score(v,x))<100]
        if not alternatives:return a
        b,r=v.buildings,v.roads
        risks=exposed(b,r,p)
        if not risks:return a
        threats=[]
        margin=1. if v.road_award==p else .58
        for q,i,cut,cost in risks:
            ready=availability(self.beliefs(q),cost) if funded else (.65 if cost==DIRECT else .32)
            threats.append((i,margin*ready*cut*(1.-.09*((q-p)%4-1))/3))
        ref=removal(threats,a.args[0])
        def holder(x):
            j=x.args[0]
            b0=b[:j]+((p,1),)+b[j+1:]
            return Game.award(tuple(longest_road(b0,r,s) for s in range(4)),5,v.road_award)
        h=holder(a)
        best,value=a,.025
        for x,z in alternatives:
            gain=ref-removal(threats,x.args[0])
            d=z-base+w*gain
            if gain>0 and d>value and holder(x)==h:best,value=x,d
        self.road_guard_info=(a,best,ref,len(risks))
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return SettlementRoadGuardBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        settlement_road_guard=settings(model["settlement_road_guard"]))
