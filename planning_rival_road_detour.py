"""Rerank a paid road by rival expansion lost after accounting for alternate paths."""
from math import isfinite

from planning_certified_finish import award_after
from planning_shared_corridor import paths,qualities
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-rival-road-detour-v1"
DISCOUNT=(1.,.66,.43,0.)


def settings(c):
    exact,w=c["detour"],c["weight"]
    if type(exact) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid rival road detour settings")
    return exact,w


def portfolio(sites,q,edge=None,detour=False):
    """Nominal compares one cheapest path; detour enumerates all bounded paths."""
    scores=[]
    mask=0 if edge is None else 1<<edge
    for v,es in sites:
        shortest=min(es,key=lambda z:(z.bit_count(),z))
        if not shortest&mask:
            d=shortest.bit_count()
        elif detour:
            d=min((z.bit_count() for z in es if not z&mask),default=3)
        else:
            d=3
        scores.append(q[v]*DISCOUNT[d])
    return sum(w*x for w,x in zip((1.,.42),sorted(scores,reverse=True)))


def place(r,e,p):
    return r[:e]+(p,)+r[e+1:]


class RivalRoadDetourBot(WinningOfferBot):
    def __init__(self,*args,offer,rival_road_detour):
        super().__init__(*args,offer=offer)
        self.rival_road_detour=rival_road_detour
        self.detour_info=None

    def choose(self,v):
        self.detour_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        detour,w=self.rival_road_detour
        p=v.seat
        if (not w or locked or self.last_certificate or self.last_winning_quote or
            v.phase!="main" or v.offer is not None or a.kind!="road" or v.scores[p]>=8 or
            any(x.kind in ("city","settlement") for x in v.actions)):
            return a
        opts=[x for x in v.actions if x.kind=="road"]
        if len(opts)<2:return a
        ref=self.score(v,a)
        if ref>=100:return a
        opts=[(x,z) for x in opts if x!=a and ref-3<=(z:=self.score(v,x))<100]
        if not opts:return a
        rr=v.roads;b=v.buildings
        q=qualities(v.board)
        rivals=[(r,paths(b,rr,r)) for r in range(4) if r!=p and b.count((r,1))<5]
        masks=0
        for _,sites in rivals:
            for _,rows in sites:
                for mask in rows:masks|=mask
        if not any(masks&(1<<x.args[0]) for x,_ in (*opts,(a,ref))):return a
        roots=[(r,s,portfolio(s,q)) for r,s in rivals]
        def strength(r):
            return (.58+.42*v.scores[r]/9)*(.97-.08*((r-p)%4-1))
        def evaluation(x):
            val=sorted((strength(r)*(before-portfolio(s,q,x.args[0],detour))
                       for r,s,before in roots),reverse=True)
            return sum(m*n for m,n in zip((1.,.30),val))
        holder=award_after(b,place(rr,a.args[0],p),v.road_award)
        start=evaluation(a)
        best,d=a,.035
        for x,z in opts:
            improvement=evaluation(x)-start
            gain=z-ref+w*improvement
            if improvement<=0 or gain<=d:continue
            if award_after(b,place(rr,x.args[0],p),v.road_award)!=holder:continue
            best,d=x,gain
        self.detour_info=(a,best)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return RivalRoadDetourBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        rival_road_detour=settings(model["rival_road_detour"]))
