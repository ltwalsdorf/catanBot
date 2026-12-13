"""Plan both legal Road Building placements before committing the first edge."""
from dataclasses import dataclass,fields
from functools import lru_cache
from math import isfinite
from board import INCIDENT,settlement_site_open
from simulator import Action,COSTS,Game,available_road_sites,longest_road
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-road-pair-v1"
FEATURES=("best_site","depth_option","port_option","road_race","hold")

@dataclass(frozen=True)
class RoadPair:
    best_site: float
    depth_option: float
    port_option: float
    road_race: float
    hold: float

KEYS=tuple(f.name for f in fields(RoadPair))

def configure(data):
    if not isinstance(data,dict) or set(data)!=set(KEYS) or any(
        type(v) not in (float,int) or not isfinite(v) or not 0<=v<=8 for v in data.values()):
        raise ValueError("Invalid Road Building planning settings")
    return RoadPair(**data)

@lru_cache(maxsize=4096)
def opened(buildings):
    return tuple(v for v in range(len(buildings)) if settlement_site_open(buildings,v))

@lru_cache(maxsize=10000)
def linked(buildings,roads,seat):
    if buildings.count((seat,1))>=5:
        return ()
    return tuple(v for v in opened(buildings) if any(roads[e]==seat for e in INCIDENT[v]))

@lru_cache(maxsize=16384)
def length(buildings,roads,seat):
    return longest_road(buildings,roads,seat)

def place(roads,seat,edge):
    return roads[:edge]+(seat,)+roads[edge+1:]

def plan(bot,v,firsts,n):
    """Return only mechanically legal sequences; the caller can recompute after edge one."""
    p=v.seat
    c=bot.road_pair
    b,r=v.buildings,v.roads
    open_before=set(linked(b,r,p))
    others=tuple(length(b,r,s) for s in range(4))
    best_other=max(x for s,x in enumerate(others) if s!=p)
    base_length=others[p]
    built_ports={q for x,y,q in v.board.ports if any(b[s] and b[s][0]==p for s in (x,y))}
    opened_sites=opened(b)
    port_value={}
    for x,y,t in v.board.ports:
        for site in (x,y):
            if t not in built_ports:
                port_value[site]=1.0 if t is None else .70
    deficit=sum(max(0,h-x) for x,h in zip(v.hand,COSTS["settlement"]))
    stock=15-r.count(p)
    sites={q:bot.site_value(v,q) for q in opened_sites}
    def award(road,initial):
        arr=list(others);arr[p]=length(b,road,p)
        return arr[p],Game.award(arr,5,initial)
    seen={}
    def evaluate(next_r,m,holder):
        key=(next_r,holder)
        if key in seen:return seen[key]
        l,h=award(next_r,holder)
        unlock=set(linked(b,next_r,p))-open_before
        best=max((sites[s] for s in unlock),default=0)
        front=sum(sorted((sites[s] for s in unlock),reverse=True)[:3])/13
        level=0 if not unlock else 1/(1+.42*deficit)
        # A route with no immediate site may still open useful frontier.
        depth=0.
        if c.depth_option and len(unlock)<2 and stock>m and b.count((p,1))<5:
            new_edges=set(available_road_sites(b,next_r,p))-available0
            nearby={site for site in opened_sites if site not in open_before and site not in unlock
                    and any(e in new_edges for e in INCIDENT[site])}
            depth=max((sites[s] for s in nearby),default=0)/10
        gained=h==p and v.road_award!=p
        wins=gained and v.scores[p]>=8
        race=(2.4*gained+.65*(l-base_length)+.38*gained*min(3,max(0,l-best_other)))
        value=1000*wins+(c.best_site*((.50+.50*level)*best/7+.18*front)
              +c.depth_option*depth+c.port_option*max((port_value.get(q,0) for q in unlock),default=0)
              +c.road_race*race)
        seen[key]=value
        return value
    available0=set(firsts)
    result=[]
    for e in firsts:
        next_r=place(r,p,e)
        l,h=award(next_r,v.road_award)
        choices=available_road_sites(b,next_r,p) if n==2 and not (h==p and v.road_award!=p and v.scores[p]>=8) else ()
        if choices:
            value,f=max((evaluate(place(next_r,p,f),2,h),f) for f in choices)
            seq=(e,f)
        else:
            value=evaluate(next_r,1,v.road_award)
            seq=(e,)
        result.append((value,seq))
    return tuple(result)

class RoadPairBot(WinningOfferBot):
    def __init__(self,*args,offer,pair):
        super().__init__(*args,offer=offer)
        self.road_pair=pair
        self.free_remaining=0
        self.exposed=0
        self.last_pair=()

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="development" and e.data==(v.seat,"roads"):
                self.free_remaining=2
            elif e.kind=="build" and e.data[:2]==(v.seat,"road") and not any(e.data[-1]):
                self.free_remaining=max(0,self.free_remaining-1)
            elif e.kind in ("turn","win"):
                self.free_remaining=0

    def choose(self,v):
        self.last_pair=()
        queued=bool(self.cert_queue)
        a=super().choose(v)
        if queued or self.last_certificate or self.last_winning_quote:return a
        c=self.road_pair
        if v.phase=="main" and a==Action("roads") and c.hold and v.scores[v.seat]<=7:
            candidates=available_road_sites(v.buildings,v.roads,v.seat)
            if not candidates:return a
            self.exposed+=1
            val,seq=max(plan(self,v,candidates,2))
            if val<c.hold:
                # Repeat the incumbent's decision on the same view excluding
                # this card; never roll early or retry a nonexisting legal move.
                from dataclasses import replace
                alt=super().choose(replace(v,actions=tuple(x for x in v.actions if x!=a)))
                self.last_pair=(a,alt,seq,val)
                return alt
        if v.phase!="free_road" or a.kind!="road" or not self.free_remaining:return a
        firsts=[x.args[0] for x in v.actions if x.kind=="road"]
        if len(firsts)<2:return a
        self.exposed+=1
        rows=plan(self,v,firsts,self.free_remaining)
        anchor=next(s for s,q in rows if q[0]==a.args[0])
        next_score,seq=max(rows,key=lambda t:(t[0],t[1][0]==a.args[0],-t[1][0]))
        if next_score<=anchor+.035:return a
        alt=Action("road",(seq[0],))
        self.last_pair=(a,alt,seq,next_score-anchor)
        return alt

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RoadPairBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),pair=configure(cfg["road_pair"]))
