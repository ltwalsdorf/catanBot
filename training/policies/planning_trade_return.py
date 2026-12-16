"""Rerank ordinary opening quotes using learned realized follow-through."""
from math import isfinite
from planning_counteroffer import possible_builds
from planning_trade_memory import QuoteBook, features, COARSE
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import change
from simulator import COSTS,covers
from weighted_bot import build_deficit

ARCH="planning-trade-return-v1"
FIELDS=("its_paid_improvement","its_point_unlock","its_point_lost","its_buy_change","its_frontier",
        "rival_paid_improvement","rival_point_unlock","rival_point_lost","rival_buy_change","rival_next",
        "own_stock","own_discard_change","rival_score_gap","turn","prior","price_vs_point",
        "affordability_vs_point","own_points_available","rival_points_available")
WIDTH=COARSE+len(FIELDS)
MAX_LOOK=6

def goals(v,seat):
    return tuple(COSTS[k] for k in possible_builds(v,seat) if k in ("city","settlement"))

def build_features(v,costs,before,after):
    d,e=(min((build_deficit(h,c) for c in costs),default=3) for h in (before,after))
    buy=(int(covers(after,COSTS["buy"]))-int(covers(before,COSTS["buy"]))) if v.development_remaining else 0
    return (d-e)/3.,float(d>0 and e==0),float(d==0 and e>0),float(buy),float(bool(costs))

def encode(bot,v,prior,a):
    p,g,t=a.args
    belief=bot.beliefs(p)
    x=features(bot.quote_book,v,p,g,t,belief)[:COARSE]
    after=change(v.hand,g,t)
    z=build_features(v,goals(v,v.seat),v.hand,after)
    rival_goals=goals(v,p)
    rival=[0.]*5;mass=0.
    for h,w in sorted(belief.items(),key=lambda row:-row[1])[:32]:
        if not covers(h,t):continue
        b=build_features(v,rival_goals,h,change(h,t,g))
        for i,k in enumerate(b):rival[i]+=w*k
        mass+=w
    if mass:rival=[k/mass for k in rival]
    return (*x,*z[:4],float(covers(after,COSTS["road"]))-float(covers(v.hand,COSTS["road"])),
            *rival[:4],(4-(p-v.seat)%4)/3.,min(sum(v.hand),12)/12.,
            float(sum(after)>7)-float(sum(v.hand)>7), (v.scores[p]-v.scores[v.seat])/9.,
            min(v.turn,100)/100.,min(5.,prior)/5.,x[1]*z[1],x[4]*z[1],z[4],rival[4])

def config(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","scale"}:raise ValueError("Invalid trade return")
    w,s=raw["weights"],raw["scale"]
    if (not isinstance(w,list) or len(w)!=WIDTH or any(type(v) not in (int,float) or not isfinite(v) or
        abs(v)>25 for v in w) or type(s) not in (int,float) or not isfinite(s) or not 0<=s<=5):
        raise ValueError("Invalid trade return coefficients")
    return tuple(w),s

def adjust(prior,w,x,scale,anchor=0.):
    estimate=sum(b*c for b,c in zip(w,x))-anchor
    return prior*(1+min(.35,max(-.35,scale*estimate)))

class TradeReturnBot(WinningOfferBot):
    def __init__(self,*args,offer,trade_return,collect=False):
        super().__init__(*args,offer=offer)
        self.trade_return=trade_return
        self.quote_book=QuoteBook()
        self.collect=collect
        self.menu=()
        self.return_info=None

    def observe(self,v):
        super().observe(v)
        self.quote_book.observe(e for e in v.events if e.viewers is None)

    def choose(self,v):
        self.menu=()
        self.return_info=None
        a=super().choose(v)
        if (a.kind!="offer" or not self.menu or self.last_winning_quote or self.last_certificate
                or not any(a==quote for _,quote,_ in self.menu)):
            return a
        w,scale=self.trade_return
        row=next(z for z in self.menu if z[1]==a)
        anchor=sum(b*c for b,c in zip(w,row[2]))
        best=a
        if scale:
            best=max(self.menu,key=lambda z:(adjust(z[0],w,z[2],scale,anchor),z[1]==a))[1]
        self.return_info=a,best
        return best

    def offers(self,v):
        ranked=list(super().offers(v))
        w,scale=self.trade_return
        if (not scale and not self.collect) or v.scores[v.seat]>=8 or not ranked:
            yield from ranked
            return
        good=[(s,a) for s,a in ranked if s>0 and a.args[0] is not None]
        if len({a for _,a in good})<2:
            yield from ranked
            return
        good=sorted(good,key=lambda t:-t[0])[:MAX_LOOK]
        peak=good[0][0]
        self.menu=tuple((s,a,encode(self,v,s,a)) for s,a in good if s>=peak*.57)
        yield from ranked

def make(seed,seat,c,collect=False):
    return TradeReturnBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),trade_return=config(c["trade_return"]),collect=collect)

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return make(seed,seat,c)
