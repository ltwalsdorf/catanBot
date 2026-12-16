"""Learn from publicly observed robber targeting after our previous thefts."""
from collections import Counter
from math import isfinite

from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-robber-reaction-v1"
WINDOW=12


def settings(c):
    if type(c) is not dict or set(c)!={"history","weight"}:
        raise ValueError("Invalid robber reaction settings")
    h,w=c["history"],c["weight"]
    if type(h) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=15:
        raise ValueError("Invalid robber reaction coefficient")
    return h,w


class Ledger:
    def __init__(self,p):
        self.p=p
        self.turn=0
        self.pending={}
        self.counts=Counter()
        self.hits=Counter()

    def observe(self,events):
        # The public robber and steal events for one move are emitted in the
        # same update. A robber move with no victim is a non-hit, not missing.
        victims={e.data[0]:e.data[1] for e in events if e.kind=="steal" and e.viewers is None}
        for e in events:
            if e.kind=="turn":
                self.turn+=1
            elif e.kind=="robber" and e.viewers is None:
                q=e.data[0]
                victim=victims.get(q)
                if q==self.p:
                    if victim is not None:self.pending[victim]=self.turn
                    continue
                t=self.pending.pop(q,None)
                hot=t is not None and self.turn-t<=WINDOW
                self.counts[q,hot]+=1
                self.hits[q,hot]+=victim==self.p

    def model(self,q):
        pool=[sum(self.counts[s,h] for s in range(4) if s not in (q,self.p)) for h in (False,True)]
        if sum(pool)+self.counts[q,False]+self.counts[q,True]<5 or pool[1]+self.counts[q,True]<2:
            return None
        base=(self.hits[q,False]+1.)/(self.counts[q,False]+3.)
        r=[]
        for i,hot in enumerate((False,True)):
            hits=sum(self.hits[s,hot] for s in range(4) if s not in (q,self.p))
            pool_rate=(hits+1.)/(pool[i]+3.)
            r.append((self.hits[q,hot]+3*base+2*pool_rate)/(self.counts[q,hot]+5))
        return base,r[0],r[1]


def risk(v,q,model,history):
    calm,baseline,hot=model
    # Public opportunity, not an assumption about which card fishers hold.
    ready=min(1.,.30+.17*v.development_sizes[q]+.10*v.knights_played[q])
    contrast=(hot-baseline) if history else .22*calm
    return ready*contrast


class RobberReactionBot(WinningOfferBot):
    def __init__(self,*args,offer,robber_reaction):
        super().__init__(*args,offer=offer)
        self.robber_reaction=robber_reaction
        self.reaction=Ledger(self.tracker.seat)
        self.reaction_info=None

    def observe(self,v):
        super().observe(v)
        self.reaction.observe(v.events)

    def choose(self,v):
        self.reaction_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        hist,w=self.robber_reaction
        p=v.seat
        if (not w or lock or self.last_certificate or self.last_winning_quote
            or v.phase!="robber" or active_seat(v)!=p or a.kind!="robber" or a.args[1] is None
            or v.scores[p]>=8 or max(v.scores)>=9 or v.turn<20):
            return a
        tile,q=a.args
        model=self.reaction.model(q)
        if model is None:return a
        base=self.score(v,a)
        if base>=100:return a
        initial=risk(v,q,model,hist)
        best,benefit=a,.03
        options=0
        for x in v.actions:
            if x.kind!="robber" or x.args[0]!=tile or x.args[1] in (q,None):continue
            target=x.args[1]
            m=self.reaction.model(target)
            if m is None:continue
            score=self.score(v,x)
            if score>100 or score<base-1.4:continue
            options+=1
            gain=initial-risk(v,target,m,hist)
            d=score-base+w*gain
            if gain>0 and d>benefit:best,benefit=x,d
        if options:self.reaction_info=(a,best,initial,options)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return RobberReactionBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        robber_reaction=settings(model["robber_reaction"]))
