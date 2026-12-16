"""Learn a fixed strategic route from the completed opening position."""
from dataclasses import replace
from math import isfinite
from board import TOUCHES,INCIDENT,settlement_site_open
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-opening-route-v1"
MODES=("champion","expansion","development")
WIDTH=23

def context(v):
    p=v.seat
    rates=production(v.board,v.buildings,v.robber)
    mine=rates[p]
    rivals=tuple(max(rates[q][i] for q in range(4) if q!=p) for i in range(5))
    frontier=[]
    for i,b in enumerate(v.buildings):
        if b is None and any(v.roads[e]==p for e in INCIDENT[i]) and settlement_site_open(v.buildings,i):
            frontier.append(sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[i] if v.board.numbers[t])/15.)
    ports=sum(any(v.buildings[x] and v.buildings[x][0]==p for x in (a,b)) for a,b,_ in v.board.ports)
    hand=tuple(min(n,6)/6 for n in v.hand)
    return (1.,*mine,*(x-y for x,y in zip(mine,rivals)),*hand,
            min(1.,len(frontier)/3),max(frontier,default=0.),ports/3.,
            min(mine[0],mine[1]),min(mine[2:]),min(mine[3:]),p/3.)

def route(c,x):
    mode,w,floor=c
    if mode in MODES:return MODES.index(mode)
    if mode=="static":x=(1.,)+(0.,)*(WIDTH-1)
    raw=[sum(a*b for a,b in zip(z,x)) for z in w]
    best=max(range(2),key=raw.__getitem__)
    return best+1 if raw[best]>floor else 0

def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weights","floor"}:raise ValueError("Invalid opening route")
    m,w,f=c["mode"],c["weights"],c["floor"]
    if (m not in (*MODES,"context","static") or not isinstance(w,list) or len(w)!=2 or
        any(not isinstance(z,list) or len(z)!=WIDTH or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>25 for x in z) for z in w)
        or type(f) not in (float,int) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid opening-route parameters")
    return m,tuple(map(tuple,w)),f

def specialize(p,mode):
    if mode==1:
        return replace(p,road_value=p.road_value*1.48,road_reserve=p.road_reserve*.74,
                       road_award=p.road_award*1.22,buy_value=p.buy_value*.80)
    if mode==2:
        return replace(p,road_value=p.road_value*.78,road_reserve=p.road_reserve*1.12,
                       buy_value=p.buy_value*1.23,army=p.army*1.26)
    return p

class OpeningRouteBot(WinningOfferBot):
    def __init__(self,*args,offer,opening_route):
        super().__init__(*args,offer=offer)
        self.opening_route=opening_route
        self.routes=tuple(specialize(self.policy,i) for i in range(len(MODES)))
        self.route_id=None
        self.route_context=None
        self.route_live=False

    def choose(self,v):
        if self.route_id is None and not v.phase.startswith("setup"):
            self.route_context=context(v)
            self.route_id=route(self.opening_route,self.route_context)
        self.route_live=False
        if (not self.route_id or self.cert_queue or v.phase!="main" or v.offer is not None
                or v.scores[v.seat]>5 or max(v.scores)>=8):
            return super().choose(v)
        old=self.policy
        self.policy=self.routes[self.route_id]
        self.route_live=True
        try:return super().choose(v)
        finally:self.policy=old

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return OpeningRouteBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),opening_route=configure(c["opening_route"]))
