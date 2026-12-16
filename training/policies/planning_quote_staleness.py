"""Avoid replaying declined terms while the counterparty's relevant cards are unchanged."""
from collections import deque
from math import isfinite
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import covers

ARCH="planning-quote-staleness-v1"


class RefusalBook:
    def __init__(self):
        self.turn=0
        self.open=None
        self.epoch=[[0]*5 for _ in range(4)]
        self.rows=tuple(deque(maxlen=48) for _ in range(4))

    def moved(self,seat,mask):
        for i,flag in enumerate(mask):
            if flag:self.epoch[seat][i]+=1

    def observe(self,events):
        for e in events:
            k,x=e.kind,e.data
            if k in ("offer","counter"):self.open=x[0]
            elif k=="reject" and self.open is not None:
                q=self.open;who=x[0]
                if who!=q.maker:
                    self.rows[who].append((self.turn,q.maker,q.give,q.take,tuple(self.epoch[who])))
            elif k in ("accept","cancel","trade","turn","win"):
                self.open=None
                self.turn+=k=="turn"
            if k=="gain":self.moved(x[0],x[1])
            elif k in ("build","buy"):self.moved(x[0],x[-1])
            elif k=="bank_trade":self.moved(x[0],(a or b for a,b in zip(x[1],x[2])))
            elif k=="trade":
                q=x[0]
                both=tuple(a or b for a,b in zip(q.give,q.take))
                self.moved(q.maker,both);self.moved(q.target,both)
            elif k=="steal":
                # Can't see the identity of most steals. Invalidate conservatively.
                for p in x[:2]:self.moved(p,(True,)*5)
            elif k=="discard":self.moved(x[0],(True,)*5)
            elif k=="monopoly":
                for p in range(4):self.moved(p,(i==x[1] for i in range(5)))

    def penalty(self,who,maker,give,take,style):
        total=0.
        for t,p,g,h,epochs in self.rows[who]:
            age=self.turn-t
            if age>16 or p!=maker or not covers(g,give) or not covers(take,h):
                continue
            # Refusal of a better deal is weak evidence even if it came from
            # the same maker. Only the resources in the old or new trade count.
            weight=1. if (give,take)==(g,h) else .55
            if style=="clock":
                weight*=.84**age
            else:
                shared=tuple(a or b or c or d for a,b,c,d in zip(g,h,give,take))
                stale=sum(i!=j and flag for i,j,flag in zip(epochs,self.epoch[who],shared))
                weight*=.9**age*.18**stale
            total+=weight
        return total/(1+total)


def configure(c):
    if not isinstance(c,dict) or set(c)!={"style","weight"}:
        raise ValueError("Invalid quote staleness fields")
    m,w=c["style"],c["weight"]
    if m not in ("resource","clock") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=5:
        raise ValueError("Invalid quote staleness profile")
    return m,w


class QuoteStalenessBot(WinningOfferBot):
    def __init__(self,*args,offer,quote_staleness):
        super().__init__(*args,offer=offer)
        self.quote_staleness=quote_staleness
        self.refusals=RefusalBook()
        self.staleness_info=[]

    def observe(self,v):
        super().observe(v)
        self.refusals.observe(e for e in v.events if e.viewers is None)

    def choose(self,v):
        self.staleness_info=[]
        return super().choose(v)

    def offers(self,v):
        m,w=self.quote_staleness
        for s,a in super().offers(v):
            p,give,take=a.args
            if not w or p is None or s<=0 or max(v.scores)>=8:
                yield s,a
                continue
            risk=self.refusals.penalty(p,v.seat,give,take,m)
            if risk:self.staleness_info.append((a,risk))
            yield s/(1+w*risk),a


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return QuoteStalenessBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),quote_staleness=configure(c["quote_staleness"]))
