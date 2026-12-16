"""Rerank ordinary spending by protecting two compatible future scoring builds."""
from functools import lru_cache
from math import isfinite

from board import INCIDENT,NEIGHBORS
from planning_certified_finish import advance,initial,score
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate

ARCH="planning-shared-reserve-v1"
KINDS=("end","city","settlement","road","bank")
MODES=("shared","separate")


@lru_cache(maxsize=12000)
def recipes(b,r,seat):
    s=b.count((seat,1))
    c=min(s,4-b.count((seat,2)))
    sites=tuple(i for i,x in enumerate(b) if x is None and all(b[z] is None for z in NEIGHBORS[i])
                and any(r[e]==seat for e in INCIDENT[i])) if s<5 else ()
    single=tuple(k for k,ok in (("city",c),("settlement",sites)) if ok)
    pair=tuple(ks for ks,ok in (
        (("city","city"),c>=2),
        (("city","settlement"),bool(c and sites)),
        (("settlement","settlement"),s<=3 and any(v not in NEIGHBORS[u]
                                                for i,u in enumerate(sites) for v in sites[i+1:])),
        ) if ok)
    return single,pair


def funded(hand,cost,rates):
    """Continuous same-rate port relaxation: surplus can fund deficits once."""
    delta=tuple(h-c for h,c in zip(hand,cost))
    lacking=sum(-n for n in delta if n<0)
    credits=sum(n/r for n,r in zip(delta,rates) if n>0)
    return credits+1.e-9>=lacking


def funding_clock(hand,cost,raw,ports):
    if funded(hand,cost,ports):
        return 0.
    # Nominal stock means the projected bank exchanges ignore actual finite
    # bank holdings; this is a reserve score, not a promised legal future action.
    lo,hi=0.,20.
    for _ in range(8):
        t=(lo+hi)/2
        h=tuple(x+t*y for x,y in zip(hand,raw))
        if funded(h,cost,ports):hi=t
        else:lo=t
    return hi


def value(v,s,*,mode):
    p=v.seat;b,r,h=s.buildings,s.roads,s.hand
    goals,pairs=recipes(b,r,p)
    income=production(v.board,b,v.robber)[p]
    ports=tuple(bank_rate(v.board.ports,b,p,i) for i in range(5))
    delay={k:funding_clock(h,COSTS[k],income,ports) for k in goals}
    first=max((1/(1+t/5) for t in delay.values()),default=0.)
    second=0.
    for a,b in pairs:
        # Identical recipe feasibility and same first project clock; only
        # alter whether the second may reuse the first project's cards.
        sep=max(delay[a],delay[b])
        joint=funding_clock(h,tuple(x+y for x,y in zip(COSTS[a],COSTS[b])),income,ports)
        t=joint if mode=="shared" else sep
        second=max(second,1/(1+t/5))
    return .72*(score(s,p)-v.scores[p])+.64*first+.56*second-.022*max(0,sum(h)-7)


def options(bot,v,a,*,locked,mode):
    if type(locked) is not bool or mode not in MODES:
        raise ValueError("Invalid reserve mode or proof lock")
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
            or v.offer is not None or a.kind not in KINDS or not 3<=v.scores[v.seat]<=8
            or max(v.scores)>=9):
        return ()
    old=bot.score(v,a)
    if old>=100:
        return ()
    candidates=[]
    for b in v.actions:
        if b==a or b.kind not in KINDS:
            continue
        s=bot.score(v,b)
        if s>=100:
            return ()
        if s>=old-2.6:
            candidates.append((b,s-old))
    if not candidates:
        return ()
    candidates.sort(key=lambda z:(-z[1],z[0].kind,z[0].args))
    root=initial(v)
    def state(x):
        return root if x.kind=="end" else advance(root,v.seat,v.board,x)
    # Keep a true paired-project menu: some single-only positions would
    # otherwise make both arms identical and add unnecessary overhead.
    taken=[(a,0.,state(a))]+[(b,s,state(b)) for b,s in candidates[:5]]
    if not any(recipes(s.buildings,s.roads,v.seat)[1] for _,_,s in taken):
        return ()
    before=value(v,taken[0][2],mode=mode)
    return tuple((x,gap,value(v,s,mode=mode)-before) for x,gap,s in taken[1:])


def select(a,opts,*,weight):
    q=max(opts,key=lambda x:(x[1]+weight*x[2],x[0].kind,x[0].args),default=None)
    if q is None:return a,0.,0.
    b,g,d=q
    return (b if g+weight*d>.055 else a),g,d


def configure(d):
    if not isinstance(d,dict) or set(d)!={"mode","weight"}:
        raise ValueError("Invalid reserve fields")
    m,w=d["mode"],d["weight"]
    if m not in MODES or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=9:
        raise ValueError("Invalid reserve mode or weight")
    return m,w


class SharedReserveBot(WinningOfferBot):
    def __init__(self,*args,offer,shared_reserve):
        super().__init__(*args,offer=offer)
        self.shared_reserve=shared_reserve
        self.reserve_turn=-1
        self.reserve_info=None

    def choose(self,v):
        self.reserve_info=None
        locked=bool(self.cert_queue) or self.reserve_turn==v.turn
        a=super().choose(v)
        m,w=self.shared_reserve
        if not w:return a
        opts=options(self,v,a,locked=locked,mode=m)
        b,g,d=select(a,opts,weight=w)
        if opts:self.reserve_info=a,b,g,d
        if a!=b:self.reserve_turn=v.turn
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return SharedReserveBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),shared_reserve=configure(c["shared_reserve"]))
