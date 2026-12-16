"""Compare the same reserved build-and-trade package in opposite orders."""
from dataclasses import replace
from math import isfinite
from planning_certified_finish import initial,advance,score
from planning_commit_finish import rebuilt
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS,covers

ARCH="planning-trade-sequence-v1"
OFFER=Action("offer")
REJECT=Action("reject")
END=Action("end")


def after_build(bot,v,a):
    p=v.seat;root=initial(v)
    out=advance(root,p,v.board,a)
    if out.road_holder!=v.road_award:return None
    scores=list(v.scores);scores[p]=score(out,p)
    sizes=list(v.hand_sizes);sizes[p]=sum(out.hand)
    w=replace(v,buildings=out.buildings,roads=out.roads,hand=out.hand,bank=out.bank,
              scores=tuple(scores),hand_sizes=tuple(sizes),road_award=out.road_holder)
    w=rebuilt(w,bot.dev_played or not bot.dev_history_seen)
    extra=(END,OFFER) if sum(w.hand) else (END,)
    if w.development_remaining and covers(w.hand,COSTS["buy"]):extra+=(Action("buy"),)
    return replace(w,actions=w.actions+extra)


def package(bot,v,a,minimum):
    if (a.kind not in ("city","settlement") or v.phase!="main" or v.offer is not None
        or active_seat(v)!=v.seat or bot.last_offer==v.turn or OFFER not in v.actions
        or not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9):
        return None
    post=after_build(bot,v,a)
    if post is None or OFFER not in post.actions:return None
    offers=list(bot.offers(post))
    if not offers:return None
    value,q=max(offers,key=lambda z:z[0])
    rival,give,take=q.args
    # Both the negotiation and the reserved build fit even if the bank never
    # pays and the requested incoming cards are ignored.
    if (rival is None or q.kind!="offer" or not covers(post.hand,give)
            or not covers(v.hand,tuple(x+y for x,y in zip(COSTS[a.kind],give)))):
        return None
    margin=value-max(bot.score(post,z) for z in post.actions if z!=OFFER)
    if margin<minimum:return None
    return q,margin


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"order","margin"}:
        raise ValueError("Invalid trade sequence checkpoint")
    o,m=raw["order"],raw["margin"]
    if o not in ("early","late") or type(m) not in (int,float) or not isfinite(m) or not 0<=m<=4:
        raise ValueError("Invalid trade sequence settings")
    return o,m


class TradeSequenceBot(WinningOfferBot):
    def __init__(self,*a,sequence,**kw):
        super().__init__(*a,**kw)
        self.sequence=sequence
        self.pending_package=None
        self.package_step=None

    def choose(self,v):
        self.package_step=None
        if self.pending_package is not None and v.turn!=self.pending_package[0]:
            self.pending_package=None
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if locked or self.last_certificate or self.last_winning_quote:
            self.pending_package=None
            return a
        order,margin=self.sequence
        if self.pending_package is not None:
            t,build,q=self.pending_package
            if v.offer is not None:
                # The comparison is of the same original price. A new
                # counter is not pre-authorized and may consume reserved cards.
                if v.offer.maker!=v.seat and REJECT in v.actions:
                    return REJECT
                return a
            self.pending_package=None
            if order=="early" and build in v.actions:
                self.package_step=("finish",build,q)
                return build
            if order=="late" and OFFER in v.actions and covers(v.hand,q.args[1]):
                self.package_step=("quote",build,q)
                self.last_offer=v.turn
                return q
            return a
        result=package(self,v,a,margin)
        if not result:return a
        q,edge=result
        self.pending_package=(v.turn,a,q)
        self.package_step=("start",a,q,edge)
        if order=="early":
            self.last_offer=v.turn
            return q
        return a


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return TradeSequenceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),sequence=settings(c["trade_sequence"]))
