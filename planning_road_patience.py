"""Defer a discretionary road only when its nearby project can wait."""
from functools import lru_cache
from math import isfinite
from board import INCIDENT,NEIGHBORS
from planning_road_frontier import reachable
from planning_site_portfolio import site_pips
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS,longest_road
from weighted_bot import build_deficit

ARCH="planning-road-patience-v1"
END=Action("end")
FEATURES=("road_slack","city_reserve","army_reserve","usable_site_quality","contest","roll_discard",
          "funded_next_road","road_margin","city_one_card","coastal_reach")

@lru_cache(maxsize=8192)
def length(b,r,p):return longest_road(b,r,p)

def context(bot,v,a,locked=False):
    if (locked or bot.last_certificate or bot.last_winning_quote or a.kind!="road" or
        v.phase!="main" or v.offer is not None or v.seat!=active_seat(v) or END not in v.actions or
        not 7<=v.turn<=120 or v.scores[v.seat]>=8 or max(v.scores)>=9 or
        any(x.kind in ("settlement","city") for x in v.actions)):
        return ()
    p=v.seat;b=v.buildings;r=v.roads;h=v.hand
    z,e=a.args[0],bot.score(v,a)
    if e>=100 or bot.score(v,END)<e-7.:return ()
    after=r[:z]+(p,)+r[z+1:]
    rival=max(length(b,r,j) for j in range(4) if p!=j)
    now=length(b,after,p)
    if v.road_award==p or now>=max(5,rival+1) or (now>=4 and now>=rival):
        return ()
    old=dict(reachable(b,r,p,1))
    new=dict(reachable(b,after,p,1))
    sites=[(s,d) for s,d in new.items() if d<old.get(s,2)]
    pip=site_pips(v.board);rates=production(v.board,b,v.robber)[p]
    best=0.;contest=0.;port=0.
    harbor={u for x,y,_ in v.board.ports for u in (x,y)}
    for s,d in sites:
        risk=max((1. if b.count((q,1))<5 and any(r[k]==q for k in INCIDENT[j]) else 0.
                  for q in range(4) if q!=p for j in (s,*NEIGHBORS[s])),default=0.)
        gaps=sum(max(0,c+d*z-(a-b)) for c,z,a,b in zip(COSTS["settlement"],COSTS["road"],h,COSTS["road"]))
        quality=sum(pip[s])/12./(1+.4*gaps+.6*d)
        best=max(best,quality);contest=max(contest,quality*risk)
        port=max(port,quality*float(s in harbor))
    can_city=b.count((p,2))<4 and b.count((p,1))>0
    city=build_deficit(h,COSTS["city"]) if can_city else 7
    dev=build_deficit(h,COSTS["buy"]) if v.development_remaining else 5
    det=(min(rates[:2]),1/(1+city),1/(1+dev),best,contest,
         float(sum(h)>7),float(min(h[:2])>1),e/7,float(city==1),port)
    return det

def simple(x,kind):
    slack,city,dev,site,contest,over,funded,margin,one,port=x
    if kind=="reserve":
        return .55*city+.25*dev-.55*site-.50*contest-.35*over-.18*funded-.18*margin
    if kind=="city":
        return .53*city+.20*one+.17*dev-.58*site-.44*contest-.42*over-.16*funded-.16*margin
    if kind=="route":
        return .22*city+.16*dev+.19*slack-.71*site-.60*contest-.45*over-.22*funded-.20*margin-.18*port
    raise ValueError("Unrecognized road patience strategy")

def configure(d):
    if not isinstance(d,dict) or set(d)!={"kind","floor"} or d["kind"] not in ("reserve","city","route"):
        raise ValueError("Invalid road patience fields")
    f=d["floor"]
    if type(f) not in (int,float) or not isfinite(f) or not -.75<=f<=2:
        raise ValueError("Invalid road patience threshold")
    return d["kind"],f

class RoadPatienceBot(WinningOfferBot):
    def __init__(self,*args,offer,patience):
        super().__init__(*args,offer=offer)
        self.patience=patience
        self.last_patience=()
        self.shadow_off=False
        self.queries=0
        self.adjusted=0

    def choose(self,v):
        self.last_patience=()
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.shadow_off or self.patience[1]>=2:return a
        x=context(self,v,a,lock)
        if not x:return a
        self.queries+=1
        score=simple(x,self.patience[0])
        if score<=self.patience[1]:return a
        self.adjusted+=1
        self.last_patience=(a,END,score)
        return END

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RoadPatienceBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),patience=configure(cfg["road_patience"]))
