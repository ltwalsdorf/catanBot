"""Treat new opponent finish lines as a cost of a trade, not as a fact about hidden cards."""
from dataclasses import dataclass,fields,replace
from functools import lru_cache
from math import isfinite

from planning_commit_finish import rebuilt
from planning_certified_finish import certificate
from planning_counteroffer import possible_builds, change_in_finish
from planning_trade_defense import active_seat,payer_bundles
from planning_winning_offer import (WinningOfferBot,policy as older,read_offer,read_commit,
    parameters,read_cards,read_counter,read_monopoly,read_premium,read_snake,read_defense)
from resource_tracker import change
from simulator import Action,covers


@dataclass(frozen=True)
class Threat:
    floor: float
    own_credit: float
    late_at: int
    wider_net: int
    scope: int


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={f.name for f in fields(Threat)}:
        raise ValueError("Invalid trade-threat fields")
    for k,v in raw.items():
        lo,hi={"floor":(.025,.76),"own_credit":(0,.45),"late_at":(7,9),
               "wider_net":(0,1),"scope":(1,3)}[k]
        if type(v) not in (int,float) or not isfinite(v) or not lo<=v<=hi:
            raise ValueError("Invalid trade-threat settings")
        if k in ("late_at","wider_net","scope") and type(v) is not int:
            raise ValueError("Expected integral trade-threat setting")
    return Threat(**raw)


@lru_cache(maxsize=6144)
def can_finish(board,buildings,roads,bank,seat,points,road_holder,hand,wider):
    # A hypothetical independent next main phase: no actual hand/deck lookup,
    # no predicted roll, no borrowed development cards, no trade assumption.
    from simulator import Observation
    scores=tuple(points if s==seat else 0 for s in range(4))
    v=Observation(seat,seat,"main",board,-1,buildings,roads,hand,(0,)*4,
                  (), (0,)*4,scores,bank,None,(),(),road_award=road_holder)
    v=rebuilt(v,True)
    return bool(certificate(v,3 if wider else 2,bool(wider),145 if wider else 84))


def concern(bot,v,action):
    p=bot.trade_threat
    name=action.kind
    if name in ("offer","counter"):
        if p.scope==1:return None
        rival,give,take=action.args
    elif name in ("accept","confirm") and v.offer is not None:
        if p.scope==2:return None
        rival,give,take=payer_bundles(v.offer,v.seat)
    else:
        return None
    if rival is None or v.scores[rival]<p.late_at or not covers(v.hand,give):return None
    points=v.scores[rival]
    own_after=change(v.hand,give,take)
    own_point=change_in_finish(v.hand,own_after,possible_builds(v,v.seat))
    if own_point and active_seat(v)==v.seat and v.scores[v.seat]>=9:
        return None
    def proof(h):
        return can_finish(v.board,v.buildings,v.roads,v.bank,rival,points,v.road_award,h,p.wider_net)
    weights=bot.beliefs(rival)
    if not weights:return None
    total=mass=introduced=removed=0.
    ranked=sorted(weights.items(),key=lambda x:-x[1])
    # Actual offers/counters reveal the counterparty's payment. An unmade quote
    # does not; infeasible mass must penalize the initial offer's residual.
    total=sum(w for h,w in ranked if covers(h,take))
    eligible=[(h,w) for h,w in ranked if covers(h,take)][:16]
    for h,w in eligible:
        mass+=w
        before=proof(h)
        after=proof(change(h,take,give))
        introduced+=w*(after and not before)
        removed+=w*(before and not after)
    conditional=name in ("accept","confirm","counter")
    denom=total if conditional else sum(weights.values())
    if denom<=0 or mass/denom<.06:return None
    prior=(active_seat(v)==rival)
    risk=(introduced-.35*removed)/denom
    risk*=1. if prior else .78
    credit=p.own_credit*(float(own_point)+.17*max(0,sum(take)-sum(give)))
    return risk-credit,risk,mass/denom


class TradeThreatBot(WinningOfferBot):
    def __init__(self,*args,offer,threat):
        super().__init__(*args,offer=offer)
        self.trade_threat=threat
        self.last_threat=()

    def choose(self,v):
        self.last_threat=()
        prior_offer=self.last_offer
        pending=bool(self.cert_queue and self.cert_turn==v.turn and
                     self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v)
        if v.phase!="main" or pending or self.last_certificate or self.last_winning_quote:
            return a
        data=concern(self,v,a)
        if data is None or data[0]<self.trade_threat.floor:
            return a
        if a.kind=="offer":
            # Suppress this quote only; permit a remaining ordinary decision.
            # Restore the allowance so a later materially new state can quote.
            alternative=super().choose(v)
            self.last_offer=prior_offer
            if alternative.kind in ("offer","counter"):
                return a
        else:
            alternative=Action("cancel" if a.kind=="confirm" else "reject")
            if alternative not in v.actions:return a
        self.last_threat=(a,alternative,data)
        return alternative


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-trade-threat-v1":return older(seed,seat,cfg)
    return TradeThreatBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),threat=configure(cfg["trade_threat"]))
