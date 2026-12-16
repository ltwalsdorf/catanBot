"""Test a single seller-specific concession in a counter negotiation."""
from math import isfinite

from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,covers

ARCH="planning-literal-recounter-v1"


def settings(cfg):
    mode,w=cfg["concession"],cfg["floor"]
    if type(mode) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=1:
        raise ValueError("Invalid literal recounter profile")
    return mode,w


def quote_terms(original,counter,hand,concession):
    """Keep recipient and requested resource; payment must be a literal subset."""
    if (original.maker!=counter.target or original.target!=counter.maker or
        sum(original.give)!=1 or sum(original.take)!=1 or
        original.take!=counter.give or sum(counter.take) not in (2,3) or
        not covers(counter.take,original.give) or not covers(hand,original.give)):
        return ()
    if not concession or sum(counter.take)==2:return (original.give,)
    return tuple(tuple(int(j==r)+n for j,n in enumerate(original.give))
                 for r,(x,y) in enumerate(zip(counter.take,original.give))
                 if x>y and hand[r]>y)


class LiteralRecounterBot(WinningOfferBot):
    def __init__(self,*args,offer,literal_recounter):
        super().__init__(*args,offer=offer)
        self.literal_recounter=literal_recounter
        self.original=None
        self.replied=False
        self.recounter_info=None

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="offer":
                o=e.data[0]
                self.original=o if o.maker==v.seat else None
                self.replied=False
            elif e.kind in ("trade","reject","cancel","turn","end"):
                self.original=None
                self.replied=False

    def choose(self,v):
        self.recounter_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        con,floor=self.literal_recounter
        o=v.offer
        if (not floor or locked or self.last_certificate or self.last_winning_quote or
            a.kind not in ("accept","reject") or self.replied or not self.original or
            not o or not self.counter_seen or Action("counter") not in v.actions or
            v.phase!="main" or active_seat(v)!=v.seat or o.target!=v.seat or max(v.scores)>=8):
            return a
        terms=quote_terms(self.original,o,v.hand,con)
        if not terms:return a
        goals=tuple(COSTS[k] for k in possible_builds(v,v.seat))
        anchor=change(v.hand,o.take,o.give) if a.kind=="accept" else v.hand
        preserve=tuple(c for c in goals if covers(anchor,c))
        out=[]
        for payment in terms:
            gain=self.own_value(v,o.maker,payment,o.give)
            after=change(v.hand,payment,o.give)
            if gain<floor or not all(covers(after,c) for c in preserve):continue
            out.append((gain,payment))
        self.recounter_info=(a,None)
        if not out:return a
        value,payment=max(out)
        q=Action("counter",(o.maker,payment,o.give))
        self.replied=True
        self.recounter_info=(a,q)
        return q


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return LiteralRecounterBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        literal_recounter=settings(model["literal_recounter"]))
