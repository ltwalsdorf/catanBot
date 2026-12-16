"""Use local competition for settlement sites when choosing between road and deck."""
from functools import lru_cache
from math import isfinite
from board import EDGES, TOUCHES, settlement_site_open
from simulator import SEATS, Game, available_road_sites, longest_road
from planning_winning_offer import (WinningOfferBot, policy as older, parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-frontier-switch-v1"

def settings(cfg):
    if type(cfg) is not dict or set(cfg)!={"contested","weight"} or type(cfg["contested"]) is not bool:
        raise ValueError("Invalid road/deck switch configuration")
    w=cfg["weight"]
    if type(w) not in (int,float) or not isfinite(w) or not 0<=w<=3:
        raise ValueError("Invalid road/deck switch weight")
    return cfg["contested"],w

@lru_cache(maxsize=12000)
def frontiers(b,r,s):
    opens={i for i in range(len(b)) if settlement_site_open(b,i)}
    own_direct=set()
    for i,k in enumerate(r):
        if k==s:own_direct.update(EDGES[i])
    direct=opens & own_direct
    near={i for e in available_road_sites(b,r,s) for i in EDGES[e] if i in opens and i not in direct}
    return frozenset(direct),frozenset(near)

def signal(v, contingent):
    s=v.seat
    direct,near=frontiers(v.buildings,v.roads,s)
    if (not near or v.buildings.count((s,1))>=5):
        return -.85
    rivals=[frontiers(v.buildings,v.roads,i) for i in SEATS if i!=s and v.buildings.count((i,1))<5] if contingent else []
    def worth(i):
        # Immediate rival connections are more urgent than one-road access.
        penalty=1.
        for a,b in rivals:
            penalty*= .42 if i in a else (.72 if i in b else 1.)
        pips=sum((6-abs(7-v.board.numbers[t])) for t in TOUCHES[i] if v.board.numbers[t])
        return penalty*min(1.,pips/11.)
    best=max(map(worth,near))
    ready=max(map(worth,direct),default=0.)
    # More room to build soon makes another road less urgent if a comparable
    # destination is already connected. The signal is independent of resources.
    return max(-1.,min(1.,1.65*best-1.34*ready-.60))

class FrontierSwitchBot(WinningOfferBot):
    def __init__(self,*args,offer,frontier_switch):
        super().__init__(*args,offer=offer)
        self.frontier_switch=frontier_switch
        self.evaluations=0
        self.edits=0

    def choose(self,v):
        pending=bool(self.cert_queue)
        selected=super().choose(v)
        contingent,strength=self.frontier_switch
        if (not strength or pending or self.last_certificate or self.last_winning_quote or
                v.phase!="main" or v.offer is not None or not 3<=v.scores[v.seat]<=7 or
                max(v.scores)>=9 or selected.kind not in ("road","buy")):
            return selected
        other="buy" if selected.kind=="road" else "road"
        alt=[a for a in v.actions if a.kind==other]
        if not alt:return selected
        # Keep the existing longest-road handling when a paid road would
        # actually seize the award on this move; do not invent further wins.
        if selected.kind=="road" and v.road_award!=v.seat and v.roads.count(v.seat)>=4:
            n=selected.args[0]
            rr=v.roads[:n]+(v.seat,)+v.roads[n+1:]
            ll=[longest_road(v.buildings,rr,i) for i in SEATS]
            if Game.award(ll,5,v.road_award)==v.seat:return selected
        lengths=tuple(longest_road(v.buildings,v.roads,i) for i in SEATS)
        q=self.score(v,selected,lengths)
        if q>=100:return selected
        score,a=max(((self.score(v,x,lengths),x) for x in alt),key=lambda r:r[0])
        if score<q-2.5 or score>=100:return selected
        bias=strength*signal(v,contingent)
        self.evaluations+=1
        if score-q+bias*(1 if other=="road" else -1)>.12:
            self.edits+=1
            return a
        return selected

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return FrontierSwitchBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),frontier_switch=settings(c["frontier_switch"]))
