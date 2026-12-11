"""Choose safer player trades and propose a bounded, legal counteroffer."""
from dataclasses import dataclass, fields
from math import isfinite

from planning_cards import read_cards
from planning_snake import read_snake
from planning_snake_cards import SnakeCardBot, policy as older_policy
from planning_v2 import parameters
from resource_tracker import change
from simulator import Action, COSTS, covers, bundle
from weighted_bot import build_deficit, position_build_objectives


@dataclass(frozen=True)
class Counteroffer:
    counter: float
    risk: float
    urgency: float
    breadth: float


def read_counter(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(Counteroffer)}:
        raise ValueError("Invalid counteroffer fields")
    if any(type(y) not in (int,float) or not isfinite(y) or not 0<=y<=6 for y in x.values()):
        raise ValueError("Invalid counteroffer weights")
    return Counteroffer(**x)


def possible_builds(view,seat):
    return tuple(k for k,w in position_build_objectives(view.buildings,view.roads,seat)
                 if k in ("settlement","city") and w>=4)


def change_in_finish(hand,after,objectives):
    return any(not covers(hand,COSTS[k]) and covers(after,COSTS[k]) for k in objectives)


class CounterofferBot(SnakeCardBot):
    def __init__(self,seed,seat,base,snake,cards,trade):
        super().__init__(seed,seat,base,snake,cards)
        self.deal=trade
        self.counter_seen=False
        self._trade_beliefs={}

    def observe(self,view):
        super().observe(view)
        self._trade_beliefs.clear()
        for e in view.events:
            if e.kind=="counter":
                self.counter_seen=True
            elif e.kind in ("offer","trade","cancel","turn","end"):
                self.counter_seen=False

    def beliefs(self,seat):
        if seat not in self._trade_beliefs:
            self._trade_beliefs[seat]=self.tracker.hand_probabilities(seat) if self.tracker else {}
        return self._trade_beliefs[seat]

    def own_value(self,view,rival,give,take):
        best=super().exchange_value(view,rival,give,take)
        if self.deal.urgency and view.scores[view.seat]>=7:
            after=change(view.hand,give,take)
            if change_in_finish(view.hand,after,possible_builds(view,view.seat)):
                best+=self.deal.urgency*(2 if view.scores[view.seat]>=9 else .55)
        return best

    def rival_terms(self,view,rival,give,take,*,known=False):
        objectives=possible_builds(view,rival)
        score=view.scores[rival]
        beliefs=self.beliefs(rival)
        if not beliefs:
            return (.65 if known else .35,0.)
        all_opts=position_build_objectives(view.buildings,view.roads,rival)
        total=win=positive=0.
        for hand,p in beliefs.items():
            if not covers(hand,take):
                continue
            total+=p
            after=change(hand,take,give)
            rival_gain=max((w*((1+build_deficit(after,COSTS[k]))**-2
                            -(1+build_deficit(hand,COSTS[k]))**-2) for k,w in all_opts
                            if k!="buy" or view.development_remaining),default=0)
            if rival_gain>.015:
                positive+=p
            if score>=7 and change_in_finish(hand,after,objectives):
                win+=p
        accept=(.3*total+.7*positive)
        if known and total:
            accept/=total
        return accept, (win/total if total else 0.)*(1.4 if score>=9 else .55 if score==8 else .18)

    def offers(self,view):
        p=self.deal
        if not (p.risk or p.urgency or p.breadth):
            yield from super().offers(view)
            return
        inherited={}
        for score,a in super().offers(view):
            inherited[a]=score
        if p.breadth and view.scores[view.seat]>=7:
            for out,n in enumerate(view.hand):
                if n!=1:
                    continue
                for incoming,m in enumerate(view.hand):
                    if incoming==out or m>1:
                        continue
                    give,take=bundle([out]),bundle([incoming])
                    for rival,size in enumerate(view.hand_sizes):
                        if not size or rival==view.seat:
                            continue
                        gain=self.own_value(view,rival,give,take)
                        if gain>0 and change_in_finish(view.hand,change(view.hand,give,take),possible_builds(view,view.seat)):
                            inherited[Action("offer",(rival,give,take))]=gain*p.breadth*.30
        for option,score in sorted(inherited.items(),key=lambda item:item[1],reverse=True)[:8]:
            rival,give,take=option.args
            chance,danger=self.rival_terms(view,rival,give,take)
            gain=self.own_value(view,rival,give,take)
            value=.7*score+.4*gain*chance-p.risk*danger
            if value>0:
                yield value,option

    def choose(self,view):
        if not view.offer or view.phase!="main" or not any((self.deal.counter,self.deal.risk,self.deal.urgency)):
            return super().choose(view)
        o=view.offer
        kinds={a.kind for a in view.actions}
        if "confirm" in kinds:
            # If this was our own request and the counterparty agreed, still
            # respect the winner-protection term before payment is committed.
            if o.maker==view.seat:
                rival,give,take=o.target,o.give,o.take
            else:
                rival,give,take=o.maker,o.take,o.give
            _,risk=self.rival_terms(view,rival,give,take,known=True)
            if self.own_value(view,rival,give,take)<self.deal.risk*risk:
                return Action("cancel")
            return Action("confirm")
        if "reject" not in kinds:
            return super().choose(view)
        if "accept" in kinds:
            _,risk=self.rival_terms(view,o.maker,o.take,o.give,known=True)
            if self.own_value(view,o.maker,o.take,o.give)>self.deal.risk*risk:
                return Action("accept")
        if "counter" not in kinds or self.counter_seen or not self.deal.counter:
            return Action("reject")
        choices=[]
        for outgoing,held in enumerate(view.hand):
            if not held or not o.take[outgoing]:
                continue
            for incoming,was_offered in enumerate(o.give):
                if not was_offered or outgoing==incoming:
                    continue
                give,take=bundle([outgoing]),bundle([incoming])
                if (give,take)==(o.take,o.give):
                    continue
                gain=self.own_value(view,o.maker,give,take)
                if gain<=0:
                    continue
                chance,risk=self.rival_terms(view,o.maker,give,take,known=True)
                value=gain*(.18+chance)*self.deal.counter-self.deal.risk*risk
                if value>.10:
                    choices.append((value,Action("counter",(o.maker,give,take))))
        return max(choices,key=lambda x:x[0])[1] if choices else Action("reject")


def policy(seed,seat,config):
    if config.get("architecture")!="planning-counteroffer-v1":
        return older_policy(seed,seat,config)
    return CounterofferBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                           read_cards(config["cards"]),read_counter(config["counteroffer"]))
