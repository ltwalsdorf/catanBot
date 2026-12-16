"""Learn how to preserve build options after a seven using observable game state."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import TOUCHES
from planning_v2 import LearnedPlanningBot, parameters, production
from resource_tracker import change, discard_choices
from simulator import Action, COSTS, bank_rate
from weighted_bot import build_deficit, build_objectives


@dataclass(frozen=True)
class Discard:
    progress: float = 0
    next_roll: float = 0
    reserve: float = 0
    ports: float = 0
    city: float = 0


def read_discard(data):
    if not isinstance(data,dict) or set(data)!={f.name for f in fields(Discard)}:
        raise ValueError("Invalid discard policy fields")
    if any(type(v) not in (float,int) or not isfinite(v) or not 0<=v<=5 for v in data.values()):
        raise ValueError("Invalid discard policy weights")
    return Discard(**data)


@lru_cache(maxsize=4096)
def roll_yields(board,buildings,robber,seat,bank):
    by_number=[[0]*5 for _ in range(13)]
    for v,b in enumerate(buildings):
        if b is None or b[0]!=seat:
            continue
        for t in TOUCHES[v]:
            n=board.numbers[t]
            if n and t!=robber:
                by_number[n][board.resources[t]]+=b[1]
    return tuple((6-abs(7-n),tuple(c if c<=s else 0 for c,s in zip(by_number[n],bank)))
                 for n in range(2,13) if n!=7 and any(by_number[n]))


def affordable(hand,cost,port_rates,bank):
    missing=build_deficit(hand,cost)
    if not missing:
        return True
    # One immediate trade, never counts giving up a card needed for the build.
    return (missing==1 and any(h<c and b for h,c,b in zip(hand,cost,bank))
            and any(h-c>=rate for h,c,rate in zip(hand,cost,port_rates)))


class DiscardPlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,discard):
        super().__init__(seed,seat,base)
        self.discard=discard

    def choose(self,view):
        p=self.discard
        if view.phase!="discard" or not any((p.progress,p.next_roll,p.reserve,p.ports,p.city)):
            return super().choose(view)
        n=sum(view.hand)//2
        objectives=[(COSTS[k],v*(1+.3*p.city) if k=="city" else v)
                    for k,v in build_objectives(view) if k!="buy" or view.development_remaining]
        if not objectives:
            return super().choose(view)
        seat=view.seat
        rates=production(view.board,view.buildings,view.robber)[seat]
        port_rates=tuple(bank_rate(view.board.ports,view.buildings,seat,r) for r in range(5))
        rolls=roll_yields(view.board,view.buildings,view.robber,seat,view.bank) if p.next_roll else ()
        def quick(hand):
            variance=sum(min(h,2)*(.11+max(0,.22-r)) for h,r in zip(hand,rates))
            options=[v/(1+build_deficit(hand,cost))**1.6 for cost,v in objectives]
            return p.progress*(max(options)+.18*sum(options))+p.reserve*variance
        def score(hand):
            x=quick(hand)
            if p.ports:
                x+=p.ports*.35*max((v for c,v in objectives if affordable(hand,c,port_rates,view.bank)),default=0)
            if p.next_roll:
                x+=p.next_roll*sum(prob*max((v for c,v in objectives
                    if not build_deficit(change(hand,take=draw),c)),default=0) for prob,draw in rolls)/36
            return x
        if sum(view.hand)<=24:
            choices=[change(view.hand,give=d) for d in discard_choices(view.hand,n)]
        else:
            # Bound browser latency for rare, huge hands.
            choices=[view.hand]
            for _ in range(n):
                states={h[:j]+(h[j]-1,)+h[j+1:] for h in choices for j in range(5) if h[j]}
                choices=sorted(states,key=lambda h:(quick(h),h),reverse=True)[:48]
        keep=max(choices,key=lambda h:(score(h),h))
        return Action("discard",tuple(x-y for x,y in zip(view.hand,keep)))


def policy(seed,seat,config):
    arch=config.get("architecture")
    base=parameters(config["parameters"])
    if arch=="planning-discard-v1":
        return DiscardPlanningBot(seed,seat,base,read_discard(config["discard"]))
    if arch=="planning-v2":
        return LearnedPlanningBot(seed,seat,base)
    raise ValueError("Unsupported planning architecture")
