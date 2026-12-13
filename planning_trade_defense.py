"""Protect net cards without giving up tactical or game-winning trades."""
from dataclasses import dataclass,fields,replace
from math import isfinite
from planning_cards import read_cards
from planning_counteroffer import change_in_finish,possible_builds,read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_premium import PremiumBot,read_premium,policy as older
from planning_v2 import parameters
from resource_tracker import change
from simulator import Action,COSTS,SEATS,covers


@dataclass(frozen=True)
class TradeDefense:
    loss: float
    own_build: float
    opponent: float
    immediate_threat: float
    reserve: float


def read_defense(raw):
    if not isinstance(raw,dict) or set(raw)!={f.name for f in fields(TradeDefense)}:
        raise ValueError("Invalid trade defense fields")
    if any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=15 for x in raw.values()):
        raise ValueError("Invalid trade defense coefficient")
    return TradeDefense(**raw)


def active_seat(view):
    """The pinned four-seat engine starts at (turn=0, seat=0)."""
    return view.turn%len(SEATS)


def payer_bundles(offer,seat):
    if seat==offer.maker:return offer.target,offer.give,offer.take
    if seat==offer.target:return offer.maker,offer.take,offer.give
    raise ValueError("Acting seat is not in the trade")


class DefenseBot(PremiumBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium)
        self.trade_defense=defense

    def assess(self,view,rival,give,take):
        d=self.trade_defense
        actor=view.seat
        active=active_seat(view)
        after=change(view.hand,give,take)
        own_build=change_in_finish(view.hand,after,possible_builds(view,actor))
        if own_build and view.scores[actor]>=9 and actor==active:
            return True,True
        own_buy=bool(view.development_remaining and covers(after,COSTS["buy"]) and not covers(view.hand,COSTS["buy"]))
        points=view.scores[rival]
        builds=possible_builds(view,rival)
        weights=self.beliefs(rival)
        mass=imminent=0.
        for hand,p in weights.items():
            if covers(hand,take):
                mass+=p
                if change_in_finish(hand,change(hand,take,give),builds):
                    imminent+=p
        prob=imminent/mass if mass else 0.
        # Off-turn progress is valuable, but cannot outrun the active rival.
        threat=(.40 if points<=6 else .65 if points==7 else .9 if points==8 else 1.15)
        if rival==active and points>=9:
            threat+=d.immediate_threat
        value=self.exchange_value(view,rival,give,take)
        value+=d.own_build*((1. if actor==active else .45)*own_build + .20*own_buy)
        depletion=sum(min(2,n) for n in give)-sum(min(2,max(0,h-2)) for h,n in zip(view.hand,give) if n)
        price=d.loss*(sum(give)-sum(take))+d.reserve*max(0,depletion)+d.opponent*threat*prob
        return False,value>=price

    def choose(self,view):
        if view.phase!="main" or view.offer is None:
            return super().choose(view)
        kinds={a.kind for a in view.actions}
        if not kinds.intersection(("accept","confirm")):
            return super().choose(view)
        rival,give,take=payer_bundles(view.offer,view.seat)
        if sum(give)<=sum(take):
            return super().choose(view)
        win,enough=self.assess(view,rival,give,take)
        if win:
            return Action("confirm" if "confirm" in kinds else "accept")
        original=super().choose(view)
        if enough or original.kind not in ("accept","confirm"):
            return original
        if original.kind=="confirm":
            return Action("cancel")
        # Only change the candidate list for the inherited response scorer.
        # Reject or a legal counter are still available; profitable asking is
        # otherwise exactly the released champion's behavior.
        without=replace(view,actions=tuple(x for x in view.actions if x.kind!="accept"))
        return super().choose(without)


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-defense-v1":
        return older(seed,seat,config)
    return DefenseBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                      read_cards(config["cards"]),read_counter(config["counteroffer"]),
                      read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                      read_defense(config["trade_defense"]))
