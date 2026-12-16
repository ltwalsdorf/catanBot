"""Price immediately affordable Longest Road transfers in domestic quotes."""
from functools import lru_cache
from math import isfinite
from planning_counteroffer import possible_builds,change_in_finish
from planning_trade_defense import active_seat,payer_bundles
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,Game,available_road_sites,longest_road,covers

ARCH="planning-trade-road-swing-v1"
ROAD=COSTS["road"]

def settings(c):
    if type(c) is not dict or set(c)!={"geometry","cut"} or type(c["geometry"]) is not bool:
        raise ValueError("Invalid road trade config")
    w=c["cut"]
    if type(w) not in (int,float) or not isfinite(w) or not 0<w<=1:
        raise ValueError("Invalid road trade threshold")
    return c["geometry"],w

def place(roads,e,s):return roads[:e]+(s,)+roads[e+1:]

@lru_cache(maxsize=4096)
def route_need(buildings,roads,seat,holder):
    """Exact minimum paid roads to take a new award within two legal placements."""
    old=[longest_road(buildings,roads,s) for s in range(4)]
    stock=15-roads.count(seat)
    if holder==seat or not stock or old[seat]<3 or old[seat]+2<5 or (
            holder is not None and old[seat]+2<=old[holder]):
        return 0
    def wins(rs):
        lengths=old.copy()
        lengths[seat]=longest_road(buildings,rs,seat)
        return Game.award(lengths,5,holder)==seat
    next_=[place(roads,e,seat) for e in available_road_sites(buildings,roads,seat)]
    if any(wins(r) for r in next_):return 1
    if stock>=2 and any(wins(place(r,e,seat)) for r in next_
                        for e in available_road_sites(buildings,r,seat)):
        return 2
    return 0

def probability(holds,payment,incoming,needs):
    if not needs:return 0.
    cost=tuple(x*needs for x in ROAD)
    total=gain=0.
    for h,w in holds.items():
        if w<=0 or not covers(h,payment):continue
        total+=w
        gain+=w*(not covers(h,cost) and covers(change(h,payment,incoming),cost))
    return gain/total if total>=1e-7 else None

def assess(bot,v,a,locked):
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
            or a.kind not in ("accept","confirm") or v.offer is None):
        return None
    other,give,take=payer_bundles(v.offer,v.seat)
    if (other is None or v.road_award==other or v.scores[other]<4 or v.scores[other]>=10
            or sum(give)!=sum(take) or not covers(v.hand,give)
            or not any(g and c for g,c in zip(give,ROAD))):
        return None
    if v.roads.count(other)<3 or v.roads.count(other)>=15:return None
    own=change(v.hand,give,take)
    # Never veto an exchange that newly funds a visible point now.
    if change_in_finish(v.hand,own,possible_builds(v,v.seat)):return None
    if change_in_finish(v.hand,own,("buy",)) and v.development_remaining:return None
    b=Action("cancel" if a.kind=="confirm" else "reject")
    if b not in v.actions:return None
    g,cut=bot.trade_road_swing
    needed=route_need(v.buildings,v.roads,other,v.road_award) if g else 1
    p=probability(bot.beliefs(other),take,give,needed)
    if p is None:return None
    relative=.70+.08*min(5,v.scores[other]-4)+(.17 if v.road_award==v.seat else 0.)
    tempo=1. if other==active_seat(v) else .75
    bias=p*relative*tempo
    return (b if bias>=cut else a),needed,bias

class TradeRoadSwingBot(WinningOfferBot):
    def __init__(self,*args,offer,trade_road_swing):
        super().__init__(*args,offer=offer)
        self.trade_road_swing=trade_road_swing
        self.evaluations=0
        self.edits=0
        self.route_cases=0
    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        row=assess(self,v,a,locked)
        if row is None:return a
        b,need,_=row
        self.evaluations+=1
        self.edits+=b!=a
        self.route_cases+=need>0
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return TradeRoadSwingBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),trade_road_swing=settings(c["trade_road_swing"]))
