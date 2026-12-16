"""Preserve premium counters except when public replies suggest a useful fair fallback."""
from collections import deque
from math import isfinite
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bundle,covers

ARCH="planning-counter-flex-v1"
WEIGHTS=(.23,.38,.53)

def configure(c):
    if (type(c) is not dict or set(c)!={"mode","weight"} or c["mode"] not in ("seat","pooled")
        or type(c["weight"]) not in (float,int) or not isfinite(c["weight"]) or not 0<=c["weight"]<=.65):
        raise ValueError("Invalid counter flexibility settings")
    return c["mode"],c["weight"]

def premium(q):
    return q and sum(q.give)==1 and sum(q.take) in (2,3)

class BargainBook:
    def __init__(self,seat):
        self.seat=seat
        self.turn=0
        self.original=None
        self.pending=None
        self.rows=tuple(deque(maxlen=32) for _ in range(4))
        self.is_counter=False

    def record(self,p,q,hit,afford):
        if p==self.seat or not self.is_counter or not premium(q) or p==q.maker:return
        if hit:
            w=1.
        elif self.original and self.original.maker==p and covers(self.original.give,q.take):
            w=1.
        else:
            w=afford(p,q.take)
        if w>=.10:
            self.rows[p].append((self.turn,w,float(hit)))

    def observe(self,events,afford):
        for e in events:
            if e.viewers is not None:continue
            k=e.kind
            if k=="offer":
                self.original=self.pending=e.data[0];self.is_counter=False
            elif k=="counter":
                self.record(e.data[0].maker,self.pending,False,afford)
                self.pending=e.data[0];self.is_counter=True
            elif k=="reject":
                self.record(e.data[0],self.pending,False,afford)
                if self.is_counter:self.pending=None
            elif k=="trade":
                q=e.data[0]
                self.record(q.target,q,True,afford)
                self.pending=None;self.original=None
            elif k in ("turn","win","cancel"):
                self.pending=None;self.original=None
                self.turn+=k=="turn"

    def estimate(self,p,mode):
        eligible=(p,) if mode=="seat" else tuple(k for k in range(4) if k!=self.seat)
        h=n=0.
        for q in eligible:
            for t,w,hit in self.rows[q]:
                age=self.turn-t
                if age<=36:
                    amount=w*.97**age/len(eligible)
                    h+=amount*hit;n+=amount
        return (h+1.)/(n+2.),n

def menu(bot,v,a,locked):
    orig=v.offer
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or not orig
        or a.kind!="counter" or Action("counter") not in v.actions or v.seat==active_seat(v)
        or orig.maker!=active_seat(v) or orig.target!=v.seat or max(v.scores)>=8):
        return ()
    p,give,ask=a.args
    if p!=orig.maker or sum(give)!=1 or sum(ask) not in (2,3) or not covers(v.hand,give):
        return ()
    goals=[COSTS[k] for k in possible_builds(v,v.seat)]
    out=[]
    for r,n in enumerate(ask):
        if not (n or orig.give[r]) or give[r]:continue
        take=bundle([r])
        if (give,take)==(orig.take,orig.give):continue
        after=change(v.hand,give,take)
        new_point=any(covers(after,c) and not covers(v.hand,c) for c in goals)
        own=bot.own_value(v,p,give,take)
        if own<(.12 if new_point else .32):continue
        afford=1. if covers(orig.give,take) else bot.tracker.afford_probability(p,take)
        if afford<.50:continue
        _,risk=bot.rival_terms(v,p,give,take,known=True)
        if risk>.035:continue
        out.append((Action("counter",(p,give,take)),(own+.25*new_point)*afford-2*risk))
    return tuple(out)

def select(a,rows,book,mode,w):
    if not rows or not w:return a
    conversion,n=book.estimate(a.args[0],mode)
    if n<1.0 or conversion>=w:return a
    return max(rows,key=lambda t:(t[1],t[0].args))[0]

class CounterFlexBot(WinningOfferBot):
    def __init__(self,*args,offer,counter_flex):
        super().__init__(*args,offer=offer)
        self.counter_flex=counter_flex
        self.bargain=BargainBook(self.tracker.seat)
        self.flex_info=None

    def observe(self,v):
        super().observe(v)
        self.bargain.observe(v.events,self.tracker.afford_probability)

    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        self.flex_info=None
        if not self.counter_flex[1]:return a
        rows=menu(self,v,a,locked)
        if not rows:return a
        b=select(a,rows,self.bargain,*self.counter_flex)
        self.flex_info=(a,b)
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return CounterFlexBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),counter_flex=configure(c["counter_flex"]))
