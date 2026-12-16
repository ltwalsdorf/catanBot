"""Price legal road edges by unique reachable sites and rival bottlenecks."""
from dataclasses import dataclass,fields
from functools import lru_cache
from math import isfinite

from board import EDGES,INCIDENT,TOUCHES,settlement_site_open
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,read_offer,read_commit,
    parameters,read_cards,read_counter,read_monopoly,read_premium,read_snake,read_defense)
from planning_v2 import production
from simulator import COSTS,longest_road
from weighted_bot import build_deficit


@dataclass(frozen=True)
class RoadFrontier:
    reach:float
    contest:float
    cut:float
    optionality:float
    depth:int
    margin:float


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={f.name for f in fields(RoadFrontier)}:
        raise ValueError("Invalid road frontier")
    if any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=6 for v in raw.values()):
        raise ValueError("Invalid road-frontier weights")
    if type(raw["depth"]) is not int or raw["depth"] not in (1,2,3):raise ValueError("Invalid road depth")
    return RoadFrontier(**raw)


@lru_cache(maxsize=12288)
def reachable(buildings,roads,seat,depth):
    """Minimum extra edges from an extendable owned terminal to each unique open site."""
    roots={i for i,b in enumerate(buildings) if b==(seat,1) or b==(seat,2)}
    roots.update(v for edge,owner in enumerate(roads) if owner==seat
                 for v in EDGES[edge] if buildings[v] is None)
    stock=15-roads.count(seat)
    cap=min(stock,depth)
    seen={v:0 for v in roots}
    layer=roots
    for d in range(1,cap+1):
        fresh=set()
        for i in sorted(layer):
            if buildings[i] is not None and buildings[i][0]!=seat:continue
            for e in INCIDENT[i]:
                if roads[e] is not None:continue
                j=next(v for v in EDGES[e] if v!=i)
                if buildings[j] is None and j not in seen:
                    seen[j]=d;fresh.add(j)
        layer=fresh
        if not layer:break
    if buildings.count((seat,1))>=5:
        # Once all pieces are down, new settlement options require a city first.
        return ()
    return tuple((v,d) for v,d in sorted(seen.items()) if settlement_site_open(buildings,v))


def append_edge(r,e,seat):return r[:e]+(seat,)+r[e+1:]


def edge_options(bot,v,anchor):
    own=v.seat
    plan=bot.road_frontier
    routes=v.roads
    b=v.buildings
    depth=plan.depth
    rivals=tuple(s for s in range(4) if s!=own)
    lengths=tuple(longest_road(b,routes,s) for s in range(4))
    old=bot.score(v,anchor,lengths)
    if old>=100:return ()
    base={s:dict(reachable(b,routes,s,depth)) for s in range(4)}
    rates=production(v.board,b,v.robber)
    more=len([i for i,k in enumerate(routes) if k==own])<15
    if not more:return ()
    def value(site,who):
        supply=0.
        for t in TOUCHES[site]:
            n=v.board.numbers[t]
            if n:
                r=v.board.resources[t]
                w=(6-abs(7-n))/36
                supply+=w/(.55+1.25*rates[who][r])
        portal=any(site in (x,y) for x,y,_ in v.board.ports)
        return supply+.09*portal
    def urgency(s):
        p=bot.beliefs(s)
        mass=sum(p.values())
        close=sum(w/(1+build_deficit(h,COSTS["settlement"]))**2 for h,w in p.items())
        return (.30+.70*(close/mass if mass else 0.))*(.80+.2*v.scores[s]/9)
    rival_ready={s:urgency(s) for s in rivals}
    stacks=[]
    discount=(1.,.58,.31,.16,0.)
    root=base[own]
    own_ready=max(.35,1.-.14*build_deficit(v.hand,COSTS["settlement"]))
    for a in v.actions:
        if a.kind!="road":continue
        prior=bot.score(v,a,lengths)
        if prior<old-4.:continue
        r=append_edge(routes,a.args[0],own)
        after=dict(reachable(b,r,own,depth))
        gains=[]
        contest=0.
        for vtx in sorted(set(root)|set(after)):
            before=root.get(vtx,4)
            new=after.get(vtx,4)
            delta=(discount[new]-discount[before])*value(vtx,own)
            if not delta:continue
            gains.append(delta)
            if delta>0:
                contest+=delta*max((rival_ready[s]/(1+base[s][vtx]) for s in rivals if vtx in base[s]),default=0.)
        cut=0.
        # A paid edge can close another seat's path. Compare exact alternatives,
        # excluding any site that was already out of its reachable frontier.
        if plan.cut:
            for s in rivals:
                newer=dict(reachable(b,r,s,depth))
                for vtx,dist in base[s].items():
                    if newer.get(vtx,4)>dist:
                        cut+=(discount[dist]-discount[newer.get(vtx,4)])*value(vtx,s)*rival_ready[s]
        quality=max(gains,default=0.)
        width=min(1.5,sum(max(0.,x) for x in gains)-max(0.,quality))
        edge_score=prior+plan.reach*own_ready*quality+plan.contest*contest+plan.cut*cut+plan.optionality*width
        stacks.append((a,edge_score,quality,contest,cut))
    return tuple(stacks)


class RoadFrontierBot(WinningOfferBot):
    def __init__(self,*args,offer,road_frontier):
        super().__init__(*args,offer=offer)
        self.road_frontier=road_frontier
        self.last_road_frontier=()

    def choose(self,v):
        self.last_road_frontier=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and
                       self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v)
        if (a.kind!="road" or v.phase not in ("main","free_road") or v.offer is not None or
            active_seat(v)!=v.seat or protected or self.last_certificate or self.last_winning_quote or
            not 3<=v.scores[v.seat]<=8 or not any(x.kind=="road" and x!=a for x in v.actions)):
            return a
        r=edge_options(self,v,a)
        if not r:return a
        base=next(t for t in r if t[0]==a)
        finalist=max(r,key=lambda t:(t[1],t[0]==a))
        if finalist[1]-base[1]<=self.road_frontier.margin:return a
        self.last_road_frontier=(a,finalist[0],finalist[1]-base[1],finalist[2:])
        return finalist[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-road-frontier-v1":return older(seed,seat,cfg)
    return RoadFrontierBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),road_frontier=configure(cfg["road_frontier"]))
