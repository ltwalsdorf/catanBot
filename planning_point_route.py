"""Search short deterministic lines that produce a permanent point this turn."""
from functools import lru_cache
from math import isfinite

from board import EDGES,INCIDENT,TOUCHES,settlement_site_open
from planning_certified_finish import initial,steps,advance,score
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_v2 import production
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_deficit

ARCH="planning-point-route-v1"
LEGAL_ANCHOR=("bank","road","buy","end")
FEATURES=("bias","bank_count","road_count","city","extra_spend","first_heuristic_gap",
          "gain_production","remaining_cards","nearest_new_purchase","own_points","dominant_rival",
          "road_award_points","port_gain","anchor_also_point_route","is_early")

@lru_cache(maxsize=4096)
def access(b,r,s):
    cities=tuple(i for i,q in enumerate(b) if q==(s,1)) if b.count((s,2))<4 else ()
    settlements=tuple(i for i,q in enumerate(b) if q is None and any(r[e]==s for e in INCIDENT[i])
                      and settlement_site_open(b,i)) if b.count((s,1))<5 else ()
    return {"city":cities,"settlement":settlements}

@lru_cache(maxsize=4096)
def after_one_road(buildings,roads,seat):
    """Pre-filter roads that connect to a distance-legal new settlement."""
    if buildings.count((seat,1))>=5:return {}
    out={}
    for e,p in enumerate(roads):
        if p is not None:continue
        available=tuple(i for i in EDGES[e] if settlement_site_open(buildings,i)
                        and not any(roads[x]==seat for x in INCIDENT[i]))
        if available:out[e]=available
    return out

def eligible(v,a):
    return (v.phase=="main" and v.offer is None and v.seat==active_seat(v) and
            2<=v.scores[v.seat]<=7 and max(v.scores)<9 and a.kind in LEGAL_ANCHOR and
            sum(v.hand)>=5 and not any(x.kind in ("city","settlement") for x in v.actions))

def lines(v,depth=3,use_bank=True,use_road=True):
    """Every path spends resources, finishes in a new city or settlement, and uses no randomness."""
    s=v.seat;start=initial(v);b=v.board
    initial_paths=[a for a in v.actions if a.kind in ("bank","road")]
    road_goals=after_one_road(v.buildings,v.roads,s) if use_road else {}
    appear=access(v.buildings,v.roads,s)
    if not any(appear.values()) and not road_goals:return ()
    if not initial_paths:return ()
    open=[((),start)]
    result=[];seen={start}
    for level in range(depth):
        after_paths=[]
        for prefix,state in open:
            slots=access(state.buildings,state.roads,s)
            for kind,sites in slots.items():
                if prefix and sites and covers(state.hand,COSTS[kind]):
                    if prefix[-1].kind=="road" and (kind!="settlement" or
                        not (set(sites)&set(road_goals[prefix[-1].args[0]]))):continue
                    for site in sites:
                        if prefix[-1].kind=="road" and site not in road_goals[prefix[-1].args[0]]:continue
                        done=Action(kind,(site,))
                        new=advance(state,s,b,done)
                        if score(new,s)>v.scores[s]:result.append(((*prefix,done),new))
            if level>=depth-1:continue
            moves=initial_paths if not prefix else steps(state,s,b)
            for a in moves:
                if a.kind=="bank":
                    if not use_bank or (prefix and prefix[-1].kind=="road"):continue
                elif a.kind=="road":
                    if (not use_road or a.args[0] not in road_goals or any(x.kind=="road" for x in prefix)
                        or not covers(state.hand,tuple(x+y for x,y in zip(COSTS["road"],COSTS["settlement"])))):
                        continue
                else:continue
                new=advance(state,s,b,a)
                if new in seen:continue
                seen.add(new);after_paths.append(((*prefix,a),new))
        open=after_paths
    return tuple(result)

def base_options(bot,v,a,depth=3,bank=True,road=True):
    if not eligible(v,a):return ()
    found=lines(v,depth,bank,road)
    if not found:return ()
    s=v.seat;before=production(v.board,v.buildings,v.robber)[s]
    anchor_moves={p[0][0] for p in found}
    def features(pair):
        route,pos=pair
        gain=production(v.board,pos.buildings,v.robber)[s]
        bn=sum(t.kind=="bank" for t in route)
        rn=sum(t.kind=="road" for t in route)
        cost=sum(v.hand)-sum(pos.hand)-sum(COSTS[route[-1].kind])
        leftover=min(build_deficit(pos.hand,COSTS[t]) for t in ("city","settlement","buy"))
        gap=max(-2.,min(2.,(bot.score(v,route[0])-bot.score(v,a))/4))
        port=max((bank_rate(v.board.ports,v.buildings,s,r)-bank_rate(v.board.ports,pos.buildings,s,r)
                 for r in range(5)),default=0)
        return (1.,bn/2,rn,float(route[-1].kind=="city"),cost/6,gap,sum(gain)-sum(before),
                sum(pos.hand)/10,(5-leftover)/5,v.scores[s]/10,max(v.scores)/10,
                (score(pos,s)-v.scores[s]-1)/2,port/2,float(a in anchor_moves),float(v.turn<32))
    return tuple((p,features((p,pos))) for p,pos in found)

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor","depth","bank","road"}:
        raise ValueError("Invalid point route checkpoint")
    w,f,d,b,r=(raw[k] for k in ("weights","floor","depth","bank","road"))
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or
        any(type(x) not in (int,float) or not isfinite(x) or abs(x)>8 for x in w) or
        type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5 or
        type(d) is not int or d not in (2,3) or type(b) is not bool or type(r) is not bool or not (b or r)):
        raise ValueError("Invalid point route arguments")
    return tuple(w),f,d,b,r

class PointRouteBot(WinningOfferBot):
    def __init__(self,*a,offer,route):
        super().__init__(*a,offer=offer)
        self.route_weights,self.route_floor,self.route_depth,self.route_bank,self.route_road=route
        self.point_queue=()
        self.point_turn=-1
        self.last_route=()
        self.route_checks=0

    def choose(self,v):
        queued=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v)
        self.last_route=()
        if (queued or self.last_certificate or self.last_winning_quote or v.phase!="main" or
            v.offer is not None or active_seat(v)!=v.seat):
            self.point_queue=()
            return a
        if self.point_queue and self.point_turn==v.turn and self.point_queue[0] in v.actions:
            x,*q=self.point_queue
            self.point_queue=tuple(q)
            self.last_route=("follow",a,x)
            return x
        self.point_queue=()
        if self.point_turn==v.turn:return a
        paths=base_options(self,v,a,self.route_depth,self.route_bank,self.route_road)
        if not paths:return a
        self.route_checks+=1
        val,p=max(((sum(w*x for w,x in zip(self.route_weights,f)),p) for p,f in paths),key=lambda q:q[0])
        if val<=self.route_floor:return a
        self.point_turn=v.turn
        self.point_queue=p[1:]
        self.last_route=("start",a,p,val)
        return p[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return PointRouteBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),route=configure(cfg["point_route"]))
