"""Choose expansion roads that preserve a useful site after one legal rival build."""
from functools import lru_cache
from math import isfinite

from board import EDGES, INCIDENT, NEIGHBORS, TOUCHES, settlement_site_open
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import available_road_sites

ARCH = "planning-robust-frontier-v1"
MODES = ("worst", "mean")


def put(vector,index,value):
    return vector[:index]+(value,)+vector[index+1:]


@lru_cache(maxsize=10000)
def frontier(buildings,roads,seat):
    if buildings.count((seat,1))>=5:
        return ()
    open_={i for i in range(len(buildings)) if settlement_site_open(buildings,i)}
    out={i:1. for i in open_ if any(roads[e]==seat for e in INCIDENT[i])}
    if roads.count(seat)<15:
        for e in available_road_sites(buildings,roads,seat):
            for i in EDGES[e]:
                if i in open_:
                    out.setdefault(i,.54)
    return tuple(sorted(out.items()))


@lru_cache(maxsize=3000)
def quality(board):
    ports={u for x,y,_ in board.ports for u in (x,y)}
    return tuple(.30+sum(6-abs(7-board.numbers[t]) for t in ts if board.numbers[t])/15.
                 +.10*(i in ports) for i,ts in enumerate(TOUCHES))


def portfolio(q,sites):
    ranked=sorted(((q[i]*w,i) for i,w in sites),reverse=True)
    if not ranked:
        return 0.
    first,site=ranked[0]
    return first+.24*max((v for v,i in ranked[1:] if i not in NEIGHBORS[site]),default=0.)


def scenarios(v,near):
    """Public, road-connected and distance-legal rival options; not funding forecasts."""
    nearby=set(near)
    for i in near:
        nearby.update(NEIGHBORS[i])
    # An incident rival road is necessary for an immediate cut or a blocking site.
    result=[]
    for i in sorted(nearby):
        if not settlement_site_open(v.buildings,i):
            continue
        for rival in sorted({v.roads[e] for e in INCIDENT[i]}-{None,v.seat}):
            if v.hand_sizes[rival]>=3 and v.buildings.count((rival,1))<5:
                result.append((i,rival))
    return tuple(result)


def future_value(v,roads,q,threats,*,mode):
    normal=portfolio(q,frontier(v.buildings,roads,v.seat))
    if not threats:
        return normal
    residual=[portfolio(q,frontier(put(v.buildings,i,(p,1)),roads,v.seat)) for i,p in threats]
    # A rival may do something else; share the same no-shock weight.
    stress=min(residual) if mode=="worst" else sum(residual)/len(residual)
    return .48*normal+.52*stress


def options(bot,v,anchor,*,locked,mode):
    if type(locked) is not bool or mode not in MODES:
        raise ValueError("Invalid lock or expansion mode")
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or v.offer is not None
            or anchor.kind not in ("road","end") or v.scores[v.seat]>=9):
        return ()
    alternatives=[a for a in v.actions if a.kind=="road" and a!=anchor]
    if not alternatives or v.buildings.count((v.seat,1))>=5:
        return ()
    base=bot.score(v,anchor)
    if base>=100:
        return ()
    rows=[(anchor,base,v.roads if anchor.kind=="end" else put(v.roads,anchor.args[0],v.seat))]
    for a in sorted(alternatives,key=lambda a:(bot.score(v,a),a.args),reverse=True)[:8]:
        s=bot.score(v,a)
        if base-2.4<=s<100:
            rows.append((a,s,put(v.roads,a.args[0],v.seat)))
    if len(rows)<2:
        return ()
    near={i for _,_,r in rows for i,_ in frontier(v.buildings,r,v.seat)}
    nearby=near|{i for _,_,r in rows for e,p in enumerate(r) if p==v.seat for i in EDGES[e]}
    threats=scenarios(v,nearby)
    if len(threats)<2:
        return ()
    q=quality(v.board)
    start=future_value(v,rows[0][2],q,threats,mode=mode)
    out=[]
    for a,s,r in rows[1:]:
        gain=future_value(v,r,q,threats,mode=mode)-start
        if gain>.012:
            out.append((a,s-base,gain))
    return tuple(out)


def select(anchor,options,*,weight):
    row=max(options,key=lambda x:(x[1]+weight*x[2],x[0].args),default=None)
    if row is None:
        return anchor,0.,0.
    a,gap,delta=row
    return (a if gap+weight*delta>.06 else anchor),gap,delta


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"weight","mode"}:
        raise ValueError("Invalid robust frontier fields")
    m,w=raw["mode"],raw["weight"]
    if m not in MODES or type(w) not in (float,int) or not isfinite(w) or not 0<=w<=6:
        raise ValueError("Invalid robust frontier values")
    return m,w


class RobustFrontierBot(WinningOfferBot):
    def __init__(self,*args,offer,robust_frontier):
        super().__init__(*args,offer=offer)
        self.robust_frontier=robust_frontier
        self.frontier_info=None

    def choose(self,v):
        self.frontier_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        m,w=self.robust_frontier
        if not w:
            return a
        menu=options(self,v,a,locked=lock,mode=m)
        x,g,d=select(a,menu,weight=w)
        if menu:
            self.frontier_info=a,x,g,d
        return x


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return RobustFrontierBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),robust_frontier=configure(c["robust_frontier"]))
