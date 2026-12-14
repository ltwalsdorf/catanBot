"""Select a midgame route from current public state and recent actual play."""
from collections import deque
from math import isfinite
from planning_opening_route import context as board_context,specialize,MODES,WIDTH as BOARD_WIDTH
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-midgame-route-v1"
START=16
SNAP=BOARD_WIDTH+6
WIDTH=SNAP+12

class PublicPace:
    def __init__(self):
        self.turn=0
        self.rows=deque()

    def observe(self,events):
        for e in events:
            if e.viewers is not None:continue
            if e.kind=="turn":
                self.turn+=1
                while self.rows and self.rows[0][0]<self.turn-12:self.rows.popleft()
            elif e.kind=="build":
                p,k=e.data[:2]
                if k in ("settlement","city","road"):
                    self.rows.append((self.turn,p,k))
            elif e.kind=="buy":
                self.rows.append((self.turn,e.data[0],"buy"))
            elif e.kind=="trade":
                deal=e.data[0]
                for p in (deal.maker,deal.target):self.rows.append((self.turn,p,"trade"))

    def features(self,seat,leader):
        def pair(p):
            r=[k for _,q,k in self.rows if q==p]
            return (min(4,sum(k in ("city","settlement") for k in r))/4,
                    min(6,r.count("road"))/6,min(6,r.count("buy"))/6,min(6,r.count("trade"))/6)
        own=pair(seat);lead=pair(leader)
        rival=[pair(p) for p in range(4) if p!=seat]
        return (*own,*lead,*(max(z[i] for z in rival) for i in range(4)))

def context(v,history):
    s=v.seat
    p=max((p for p in range(4) if p!=s),key=lambda p:(v.scores[p],-((p-s)%4)))
    own=(v.scores[s]-sum(k=="point" for k,_ in v.development))/9
    snap=(*board_context(v),own,v.scores[p]/9,v.hand_sizes[p]/12,
          v.development_sizes[p]/8,v.knights_played[s]/5,v.knights_played[p]/5)
    return (*snap,*history.features(s,p))

def read(c):
    if not isinstance(c,dict) or set(c)!={"mode","weights","floor"}:raise ValueError("Invalid midgame route")
    m,w,f=c["mode"],c["weights"],c["floor"]
    if (m not in (*MODES,"history","snapshot") or not isinstance(w,list) or len(w)!=2 or
        any(not isinstance(z,list) or len(z)!=WIDTH or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>25 for x in z) for z in w)
        or type(f) not in (float,int) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid midgame-route parameters")
    return m,tuple(map(tuple,w)),f

def route(c,x):
    mode,w,floor=c
    if mode in MODES:return MODES.index(mode)
    if mode=="snapshot":x=x[:SNAP]
    raw=[sum(a*b for a,b in zip(z,x)) for z in w]
    best=max(range(2),key=raw.__getitem__)
    return best+1 if raw[best]>floor else 0

class MidgameRouteBot(WinningOfferBot):
    def __init__(self,*args,offer,midgame_route):
        super().__init__(*args,offer=offer)
        self.midgame_route=midgame_route
        self.routes=tuple(specialize(self.policy,i) for i in range(3))
        self.route_id=None
        self.route_context=None
        self.route_live=False
        self.pace=PublicPace()

    def observe(self,v):
        super().observe(v)
        self.pace.observe(v.events)

    def choose(self,v):
        if self.route_id is None and v.turn>=START and v.phase=="main" and v.offer is None:
            self.route_context=context(v,self.pace)
            self.route_id=route(self.midgame_route,self.route_context)
        self.route_live=False
        if (not self.route_id or self.cert_queue or v.phase!="main" or v.offer is not None
                or v.scores[v.seat]>6 or max(v.scores)>=8):
            return super().choose(v)
        old=self.policy
        self.policy=self.routes[self.route_id]
        self.route_live=True
        try:return super().choose(v)
        finally:self.policy=old

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return MidgameRouteBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),midgame_route=read(c["midgame_route"]))
