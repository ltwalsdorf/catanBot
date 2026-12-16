"""Condition the first snake-draft plan on the public placements opponents already made."""
from functools import lru_cache
from itertools import product
from math import exp,isfinite

from planning_snake import ALL,BLOCK,board_features,legal_mask,pair_value,proxy_order
from planning_winning_offer import (WinningOfferBot, parameters, policy as previous,
    read_cards, read_commit, read_counter, read_defense, read_monopoly, read_offer,
    read_premium, read_snake)
from simulator import SETUP

ARCH="planning-draft-style-posterior-v1"
UNIFORM=(1./3,)*3


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"posterior","weight"}:
        raise ValueError("Invalid draft style checkpoint")
    p,w=raw["posterior"],raw["weight"]
    if type(p) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=8:
        raise ValueError("Invalid draft style weights")
    return p,w


def first_likelihood(profiles,allowed,chosen,style):
    """Rank likelihood, normalized over the legal menu before the public pick."""
    ranked=[j for j in proxy_order(profiles,None,style) if allowed&(1<<j)]
    r=ranked.index(chosen)
    weights=[exp(-i/3.) for i in range(len(ranked))]
    return .88*weights[r]/sum(weights)+.12/len(ranked)


def belief(profiles,picks,enabled):
    out=[UNIFORM]*4
    if not enabled:
        return out
    available=ALL
    observed=set()
    for p,j in picks:
        if not available&(1<<j):
            raise ValueError("Illegal public setup history")
        if p not in observed:
            w=[first_likelihood(profiles,available,j,t) for t in range(3)]
            s=sum(w)
            out[p]=tuple(.84*x/s+.16/3 for x in w)
            observed.add(p)
        available&=~BLOCK[j]
    return out


def forecast(profiles,allowed,owners,others,styles):
    h=list(owners)
    for seat in others:
        k=next((j for j in proxy_order(profiles,h[seat],styles[seat]) if allowed&(1<<j)),None)
        if k is None:
            break
        if h[seat] is None:
            h[seat]=k
        allowed&=~BLOCK[k]
    return allowed


class DraftStyleBot(WinningOfferBot):
    def __init__(self,*args,offer,draft_style_posterior):
        super().__init__(*args,offer=offer)
        self.draft_style_posterior=draft_style_posterior
        self.draft_change=None
        self.picks=[]

    def observe(self,v):
        super().observe(v)
        if len(self.picks)<len(SETUP):
            for e in v.events:
                if e.kind=="build" and e.data[1]=="settlement" and not any(e.data[-1]):
                    self.picks.append((e.data[0],e.data[2]))

    def choose(self,v):
        self.draft_change=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        enabled,weight=self.draft_style_posterior
        p=v.seat;n=len(self.picks)
        if (not weight or locked or self.last_certificate or self.last_winning_quote or
                v.phase!="setup_settlement" or a.kind!="settlement" or not 1<=n<=3 or
                SETUP[n]!=p or n!=sum(b is not None for b in v.buildings)):
            return a
        profiles=board_features(v.board);mask=legal_mask(v.buildings)
        owners=[next((j for j,b in enumerate(v.buildings) if b and b[0]==i),None) for i in range(4)]
        rest=SETUP[n+1:]; opponents=rest[:rest.index(p)]
        doses=belief(profiles,self.picks,enabled)
        seats=tuple(i for i in range(4) if i!=p)
        patterns=[]
        for xs in product(range(3),repeat=3):
            ds=[0]*4
            mass=1.
            for seat,s in zip(seats,xs):
                ds[seat]=s
                mass*=doses[seat][s]
            patterns.append((tuple(ds),mass))
        intervals=[(self.score(v,x),x) for x in v.actions if x.kind=="settlement"]
        intervals=sorted(intervals,key=lambda x:(-x[0],x[1].args))[:14]
        if a not in [x for _,x in intervals]:
            return a
        def values(move):
            j,=move.args
            free=mask&~BLOCK[j]
            owners[p]=j
            prefer=sorted((k for k in range(len(BLOCK)) if free&(1<<k)),
                          key=lambda k:(-pair_value(profiles,j,k,self.lookahead),k))
            @lru_cache(maxsize=64)
            def vscore(rem):
                k=next((t for t in prefer if rem&(1<<t)),None)
                return pair_value(profiles,j,k,self.lookahead) if k is not None else 0.
            shared=[vscore(forecast(profiles,free,owners,opponents,(t,)*4)) for t in range(3)]
            base=(sum(shared)/3+self.lookahead.floor*min(shared))/(1+self.lookahead.floor)
            fitted=sum(m*vscore(forecast(profiles,free,owners,opponents,s)) for s,m in patterns)
            return base, (fitted-sum(shared)/3)/(1+self.lookahead.floor)
        base,change=values(a)
        ref=self.score(v,a)+self.lookahead.forecast*base+weight*change
        best=(.025,a)
        for score,x in intervals:
            if x==a:continue
            old,delta=values(x)
            gain=score+self.lookahead.forecast*old+weight*delta-ref
            if gain>best[0]:
                best=(gain,x)
        self.draft_change=(a,best[1])
        return best[1]


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:
        return previous(seed,seat,model)
    return DraftStyleBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        draft_style_posterior=settings(model["draft_style_posterior"]))
