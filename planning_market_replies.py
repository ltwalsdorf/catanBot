"""Reprice ordinary trade offers from public, confirmed deal conversion."""
from collections import defaultdict
from math import isfinite
from planning_counteroffer import CounterofferBot
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-market-replies-v1"
FEATURES=("recipient_conversion","price_conversion","resource_conversion")
KEYS=("strength","minimum","retention","alternatives","personal","levels")

def configure(data):
    if not isinstance(data,dict) or set(data)!=set(KEYS):
        raise ValueError("Invalid reply-model fields")
    k,n,r,a,p,l=(data[x] for x in KEYS)
    if (any(type(x) not in (float,int) or not isfinite(x) for x in (k,n,r,p))
        or not 0<=k<=3 or not 1<=n<=12 or not .8<=r<=1 or not 0<=p<=3
        or type(a) is not bool or type(l) is not int or not 1<=l<=3):
        raise ValueError("Invalid reply model")
    return k,n,r,a,p,l


def price(give,take):
    return max(-1,min(2,sum(take)-sum(give)))


class ReplyBook:
    def __init__(self,seat,retention,personal):
        self.seat=seat
        self.retention,self.personal=retention,personal
        self.pending=None
        self.accepted=None
        self.samples=defaultdict(lambda: (0.,0.))
        self.turn=0
        self.updates=0

    def sample(self,quote,responder,hit,weight):
        if responder==self.seat:return
        self.updates+=1
        if quote.maker==self.seat:weight*=self.personal
        bucket=price(quote.give,quote.take)
        card=quote.give.index(1) if sum(quote.give)==1 else -1
        keys=((None,bucket,None),(responder,None,None),(responder,bucket,None))
        if card!=-1:keys+=((responder,bucket,card),)
        for key in keys:
            h,n=self.samples[key]
            self.samples[key]=h+weight*hit,n+weight

    def observe(self,events):
        for e in events:
            if e.kind=="offer":
                self.pending=e.data[0]
                self.accepted=None
            elif e.kind=="counter":
                o=e.data[0]
                if self.pending is not None:
                    self.sample(self.pending,o.maker,0.,.80)
                self.pending,self.accepted=o,None
            elif e.kind=="reject" and self.pending is not None:
                # Broadcast rejection silently advances the actual recipient;
                # the event actor, not the original target, owns this sample.
                self.sample(self.pending,e.data[0],0.,1.)
            elif e.kind=="accept" and self.pending is not None:
                self.accepted=e.data[0]
            elif e.kind=="trade":
                o=e.data[0]
                self.sample(o,o.target,1.,1.)
                self.pending=self.accepted=None
            elif e.kind=="cancel":
                # Maker cancelled: censor the observation. Approval alone is
                # not a completed deal and the recipient did not cause failure.
                self.pending=self.accepted=None
            elif e.kind in ("turn","win"):
                self.pending=self.accepted=None
                if e.kind=="turn":
                    self.turn+=1
                    if self.turn%4==0:
                        d=self.retention**4
                        for z,(h,n) in list(self.samples.items()):
                            if n*d<.02:self.samples.pop(z)
                            else:self.samples[z]=(d*h,d*n)

    def offset(self,who,give,take,minimum,levels):
        q=price(give,take)
        r=give.index(1) if sum(give)==1 else -1
        gp,gn=self.samples.get((None,q,None),(0.,0.))
        prior=(gp+1.4)/(gn+4.)
        h,n=self.samples.get((who,None,None),(0.,0.))
        # Compare to all-price table behavior with the same shrinkage.
        summary=[(p,u) for (seat,t,c),(p,u) in self.samples.items() if seat is None and c is None]
        pool=(sum(x for x,_ in summary)+2)/(sum(x for _,x in summary)+6)
        seat_adj=0. if n<minimum else (h-pool*n)/(n+4)
        h,n=self.samples.get((who,q,None),(0.,0.))
        local=0. if n<minimum else (h-prior*n)/(n+3.5)
        if levels==1:return seat_adj
        if levels==2:return .35*seat_adj+.65*local
        h,n=self.samples.get((who,q,r),(0.,0.))
        specific=0. if r==-1 or n<minimum else (h-prior*n)/(n+2.)
        return .22*seat_adj+.45*local+.33*specific


class MarketRepliesBot(WinningOfferBot):
    def __init__(self,*args,offer,reply):
        super().__init__(*args,offer=offer)
        self.reply=reply
        self.book=ReplyBook(args[1],reply[2],reply[4])
        self.last_resilience=()
        self.last_market=()
        self.market_scored=()
        self.exposed=0

    def observe(self,v):
        super().observe(v)
        self.book.observe(v.events)

    def choose(self,v):
        self.last_market=self.market_scored=()
        a=super().choose(v)
        if self.last_certificate or self.last_winning_quote or not self.market_scored:return a
        default,adjusted,keyed=self.market_scored
        if a.kind=="offer" and a!=default:
            self.last_market=(default,a,keyed[a])
            self.last_resilience=self.last_market
        else:self.last_resilience=()
        return a

    def offers(self,v):
        ranked=list(super().offers(v))
        k,minimum,_,alternatives,_,levels=self.reply
        if (not ranked or not k or not self.book.updates or v.scores[v.seat]>=8):
            yield from ranked
            return
        baseline=max(ranked,key=lambda x:x[0])[1]
        data={a:s for s,a in ranked}
        if alternatives:
            # Recover the ordinary quote displaced by a speculative premium
            # only when there is recipient evidence. Keep all incumbent bids.
            for s,a in CounterofferBot.offers(self,v):
                if a not in data and self.book.offset(*a.args,minimum,levels)>.015:
                    data[a]=s
        adjusted={}
        for a,s in data.items():
            target,give,take=a.args
            d=self.book.offset(target,give,take,minimum,levels)
            adjusted[a]=d
        if not any(adjusted.values()):
            yield from ranked
            return
        self.exposed+=1
        scores={a:s*(1+max(-.55,min(.60,k*adjusted[a]))) for a,s in data.items()}
        self.market_scored=baseline,max(scores,key=scores.get),adjusted
        yield from ((s,a) for a,s in scores.items())


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return MarketRepliesBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),reply=configure(cfg["market_replies"]))
