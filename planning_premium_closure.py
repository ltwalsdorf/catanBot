"""Use witnessed completed trades to price the chance of closing a premium offer."""
from collections import Counter,deque
from math import isfinite

from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-premium-closure-v1"
WINDOW=24


def settings(c):
    if type(c) is not dict or set(c)!={"recent","weight"}:
        raise ValueError("Invalid premium closure config")
    r,w=c["recent"],c["weight"]
    if type(r) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=2:
        raise ValueError("Invalid premium closure weight")
    return r,w


def category(o):
    a,b=sum(o.give),sum(o.take)
    if a!=1 or b not in (1,2,3):return None
    return b>1


class Closure:
    def __init__(self,p):
        self.p=p
        self.turn=0
        self.pending=None
        self.count=Counter()
        self.closed=Counter()
        self.recent=deque()

    def finish(self,o):
        if self.pending is None:return
        first=self.pending
        self.pending=None
        key=first.target,category(first)
        exact=first==o
        self.count[key]+=1
        self.closed[key]+=exact
        self.recent.append((self.turn,key,exact))

    def observe(self,events):
        for e in events:
            if e.kind=="turn":
                self.finish(None)
                self.turn+=1
                while self.recent and self.recent[0][0]<self.turn-WINDOW:self.recent.popleft()
            elif e.viewers is None and e.kind=="offer":
                self.finish(None)
                o=e.data[0]
                if self.p not in (o.maker,o.target) and category(o) is not None:self.pending=o
            elif e.viewers is None and e.kind=="trade":self.finish(e.data[0])
            elif e.viewers is None and e.kind in ("counter","cancel","win"):self.finish(None)
            # "accept" alone is not a completed transfer; a rejected first
            # recipient never gets credit for someone else's broadcast fill.

    def ratio(self,rival,recent):
        # The matched pooled and recent arms have the same observation hurdle.
        window=[(k,h) for _,k,h in self.recent if k[0]==rival]
        if len(window)<4 or not any(k[1] for k,h in window):return None
        p=(self.closed[rival,True]+.8)/(self.count[rival,True]+4.)
        e=(self.closed[rival,False]+1.2)/(self.count[rival,False]+4.)
        if recent:
            np=sum(k[1] for k,_ in window)
            hp=sum(k[1] and h for k,h in window)
            he=sum(not k[1] and h for k,h in window)
            p=(hp+4*p)/(np+4.)
            e=(he+4*e)/(len(window)-np+4.)
        # Prior relative closure is 2/3; keep extreme evidence from eliminating
        # an entire class of trades and never open a new quote on belief alone.
        return max(.45,min(1.55,1.5*p/max(.08,e)))


class PremiumClosureBot(WinningOfferBot):
    def __init__(self,*args,offer,premium_closure):
        super().__init__(*args,offer=offer)
        self.premium_closure=premium_closure
        self.closure=Closure(self.tracker.seat)
        self.closure_info=()

    def observe(self,v):
        super().observe(v)
        self.closure.observe(v.events)

    def offers(self,v):
        recent,w=self.premium_closure
        self.closure_info=()
        if (not w or v.phase!="main" or v.offer is not None or v.scores[v.seat]>=7
            or max(v.scores)>=9 or v.turn<12):
            yield from super().offers(v)
            return
        info=[]
        for value,a in super().offers(v):
            rival,give,take=a.args
            if sum(give)==1 and 2<=sum(take)<=3 and (r:=self.closure.ratio(rival,recent)) is not None:
                adjusted=value*r**w
                info.append((a,value,adjusted,r))
                yield adjusted,a
            else:yield value,a
        self.closure_info=tuple(info)


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return PremiumClosureBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        premium_closure=settings(model["premium_closure"]))
