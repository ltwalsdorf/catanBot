"""Choose a price for the same partner, or keep the cards and make a legal move."""
from math import isfinite
from planning_trade_return import WIDTH as BASE,encode
from planning_trade_memory import QuoteBook
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,SEATS,covers,longest_road

ARCH="planning-price-ladder-v1"
WIDTH=BASE+8
FALLBACK=("end","road","city","settlement","buy","bank")

def prices(bot,v,original):
    p,g,t=original.args
    if p is None or sum(g)!=1 or not 1<=sum(t)<=3:return []
    belief=bot.beliefs(p)
    variants=[]
    for i,held in enumerate(t):
        for d in (-1,1):
            total=sum(t)+d
            if not 1<=total<=min(3,v.hand_sizes[p]) or g[i] or (d<0 and not held):continue
            take=tuple(h+(d if i==j else 0) for j,h in enumerate(t))
            mass=sum(w for h,w in belief.items() if covers(h,take))
            if mass<.08:continue
            value=bot.own_value(v,p,g,take)
            if value>0:
                variants.append((d,mass,value,Action("offer",(p,g,take))))
    return [max(rows,key=lambda z:(z[1]*z[2],z[1],z[3].args))[3]
            for d in (-1,1) if (rows:=[z for z in variants if z[0]==d])]

def fallback(bot,v):
    legals=[a for a in v.actions if a.kind in FALLBACK]
    lengths=tuple(longest_road(v.buildings,v.roads,p) for p in SEATS) if any(a.kind=="road" for a in legals) else None
    return max(legals,key=lambda a:(bot.score(v,a,lengths),a.kind,a.args),default=None)

def vector(bot,v,original,alternative,prior):
    p,g,t=original.args
    anchor=encode(bot,v,prior,original)
    if alternative.kind=="offer":
        if alternative.args[0]!=p or alternative.args[1]!=g:raise ValueError("Mismatched quote partner or payment")
        alt=encode(bot,v,prior,alternative)
        change=sum(alternative.args[2])-sum(t)
        return (*(y-x for x,y in zip(anchor,alt)),0.,float(change),0.,0.,0.,0.,0.,0.)
    if alternative.kind not in FALLBACK:raise ValueError("Invalid no-deal move")
    # Center relative to the price/affordability of the existing offer; no
    # counterfactual hand or hidden opposing cards are used at decision time.
    return (*(-x for x in anchor),1.,0.,*(float(alternative.kind==k) for k in FALLBACK))

def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","margin","skip"}:raise ValueError("Invalid price ladder")
    w,m,s=raw["weights"],raw["margin"],raw["skip"]
    if (not isinstance(w,list) or len(w)!=WIDTH or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>25 for x in w)
        or type(m) not in (int,float) or not isfinite(m) or not 0<=m<=.5 or type(s) is not bool):
        raise ValueError("Invalid price ladder settings")
    return tuple(w),m,s

class PriceLadderBot(WinningOfferBot):
    def __init__(self,*args,offer,ladder,collect=False):
        super().__init__(*args,offer=offer)
        self.ladder=ladder
        self.collect=collect
        self.quote_book=QuoteBook()
        self.ladder_menu=()
        self.ladder_info=None

    def observe(self,v):
        super().observe(v)
        self.quote_book.observe(e for e in v.events if e.viewers is None)

    def choose(self,v):
        self.ladder_menu=()
        self.ladder_info=None
        queued=bool(self.cert_queue)
        a=super().choose(v)
        if (queued or a.kind!="offer" or v.offer is not None or max(v.scores)>=9 or v.scores[v.seat]>=8
                or self.last_certificate or self.last_winning_quote):
            return a
        w,margin,skip=self.ladder
        if not self.collect and not any(w):return a
        variants=prices(self,v,a)
        if not variants:return a
        # Perform no new stochastic decisions while building the comparison.
        prior=max((s for s,b in self.offers(v) if b==a),default=0.)
        menu=[(b,vector(self,v,a,b,prior)) for b in variants]
        no=fallback(self,v)
        if no is not None and skip:
            menu.append((no,vector(self,v,a,no,prior)))
        self.ladder_menu=tuple(menu)
        best=max(menu,key=lambda row:sum(x*y for x,y in zip(w,row[1])))
        b,x=best
        if sum(u*z for u,z in zip(w,x)) <= margin+(0.04 if b.kind!="offer" else 0.):
            b=a
        self.ladder_info=a,b
        # The champion already consumed its one ordinary offer for this turn.
        # Keep that marker even when skipping, so no other quote replaces it.
        return b

def make(seed,seat,c,collect=False):
    return PriceLadderBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),ladder=read(c["price_ladder"]),collect=collect)

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return make(seed,seat,c)
