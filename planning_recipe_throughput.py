"""Value a new production site by sequential, non-reusable build resources."""
from collections import Counter
from functools import lru_cache
from math import isfinite
from board import INCIDENT,settlement_site_open
from planning_certified_finish import advance,initial
from planning_spend_frontier import draws
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,covers

ARCH="planning-recipe-throughput-v1"
RECIPES=tuple(COSTS[k] for k in ("city","settlement","buy"))
WEIGHTS=(1.,1.05,.43)
CAP=tuple(2*max(c[i] for c in RECIPES) for i in range(5))


def add(a,b):
    return tuple(min(c,x+y) for c,x,y in zip(CAP,a,b))


@lru_cache(maxsize=4096)
def two_receipts(hist):
    result=Counter()
    for a,p in hist:
        for b,q in hist:
            result[add(a,b)]+=p*q
    assert sum(result.values())==36**2
    return tuple(sorted(result.items()))


@lru_cache(maxsize=32768)
def last_step(events,hand,limits):
    live=tuple((c,w) for n,c,w in zip(limits,RECIPES,WEIGHTS) if n)
    if not live:return 0.
    return sum(p*max((w for c,w in live if all(h+a>=b for h,a,b in zip(hand,d,c))),
                     default=0.) for d,p in events)/1296.


@lru_cache(maxsize=8192)
def throughput(hist,held,limits,consume):
    """Two purchase checkpoints, two public payout draws each, frozen board and costs.

    Seven is a zero-payout draw. Neither further building yield, hand changes
    from sevens/negotiations, nor expansion to a new site is forecast here.
    """
    events=two_receipts(hist)
    plan=[(j,c,w,limits[:j]+(limits[j]-1,)+limits[j+1:])
          for j,(n,c,w) in enumerate(zip(limits,RECIPES,WEIGHTS)) if n]
    total=0.
    for d,p in events:
        h=add(held,d)
        best=.76*last_step(events,h,limits)
        for j,c,w,left in plan:
            if covers(h,c):
                post=tuple(x-y for x,y in zip(h,c)) if consume else h
                best=max(best,w+.76*last_step(events,post,left))
        total+=p*best
    return total/1296.


@lru_cache(maxsize=8192)
def limits_after(b,r,p,dev):
    cities=max(0,min(2,b.count((p,1)),4-b.count((p,2))))
    site=(b.count((p,1))<5 and any(available is None and settlement_site_open(b,i) and
          any(r[e]==p for e in INCIDENT[i]) for i,available in enumerate(b)))
    return cities,int(site),min(2,dev)


def evaluate(v,a,consume):
    p=v.seat
    out=advance(initial(v),p,v.board,a)
    limits=limits_after(out.buildings,out.roads,p,v.development_remaining)
    if not any(limits):return 0.
    h=tuple(min(x,c) for x,c in zip(out.hand,CAP))
    hist=draws(v.board,out.buildings,out.bank,p,v.robber)
    return throughput(hist,h,limits,consume)


def validate(raw):
    if not isinstance(raw,dict) or set(raw)!={"consume","scale"} or type(raw["consume"]) is not bool:
        raise ValueError("Invalid production throughput settings")
    f=raw["scale"]
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=10:
        raise ValueError("Invalid throughput strength")
    return raw["consume"],f


def options(bot,v,a):
    if (a.kind not in ("city","settlement") or v.phase!="main" or v.offer is not None
            or v.scores[v.seat]>=8 or max(v.scores)>=9):
        return ()
    ref=bot.score(v,a)
    if ref>=100:return ()
    other=[(b,bot.score(v,b)-ref) for b in v.actions if b.kind==a.kind and b!=a]
    other=sorted((q for q in other if -3.<=q[1]<100-ref),key=lambda q:-q[1])[:3]
    if not other:return ()
    # Isolate production and paid reserves, not Longest Road changes.
    root=initial(v)
    rew=advance(root,v.seat,v.board,a)
    if root.road_holder!=rew.road_holder:return ()
    others=[(b,g) for b,g in other if advance(root,v.seat,v.board,b).road_holder==root.road_holder]
    return ((a,0.),*others) if others else ()


class ThroughputBot(WinningOfferBot):
    def __init__(self,*args,offer,params):
        super().__init__(*args,offer=offer)
        self.throughput=params
        self.throughput_info=None

    def choose(self,v):
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.throughput_info=None
        consume,scale=self.throughput
        if locked or self.last_certificate or self.last_winning_quote or not scale:return a
        menu=options(self,v,a)
        if not menu:return a
        # Evaluate the same options with and without paying checkpoint one.
        values=[(b,g, evaluate(v,b,True), evaluate(v,b,False)) for b,g in menu]
        def rank(index):
            best=max(values,key=lambda z:(z[1]+scale*(z[index]-values[0][index]),z[0]==a))
            gain=best[1]+scale*(best[index]-values[0][index])
            return best[0] if gain>.045 else a
        paid,free=rank(2),rank(3)
        b=paid if consume else free
        self.throughput_info=(a,b,paid,free,max(abs((p-f)-(values[0][2]-values[0][3])) for _,_,p,f in values))
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return ThroughputBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),params=validate(c["recipe_throughput"]))
