"""Pay a rare premium when an immediate build changes the game."""
from math import isfinite
from board import TOUCHES
from planning_cards import read_cards
from planning_counteroffer import possible_builds,read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,payer_bundles,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from resource_tracker import change
from simulator import Action,COSTS,covers

FEATURES=("bias","city","settlement","productive_city","early","payment",
          "liquidity","our_position","rival_position","rival_build_probability")


def qualifying(bot,view):
    if view.phase!="main" or not view.offer or active_seat(view)!=view.seat or view.scores[view.seat]>=9:
        return None
    a=Action("confirm") if Action("confirm") in view.actions else Action("accept")
    if a not in view.actions:return None
    rival,give,take=payer_bundles(view.offer,view.seat)
    excess=sum(give)-sum(take)
    if excess<=0 or excess>3 or not covers(view.hand,give):return None
    after=change(view.hand,give,take)
    kinds=possible_builds(view,view.seat)
    now=lambda k:k in kinds and covers(after,COSTS[k]) and not covers(view.hand,COSTS[k])
    city,settlement=now("city"),now("settlement")
    if not (city or settlement):return None
    yield_gain=max((sum((6-abs(7-view.board.numbers[t]))/36. for t in TOUCHES[v]
                        if t!=view.robber and view.board.numbers[t])
                    for v,b in enumerate(view.buildings) if b==(view.seat,1)),default=0.) if city else 0.
    goal=possible_builds(view,rival)
    mass=risk=0.
    for hand,p in bot.beliefs(rival).items():
        if not covers(hand,take):continue
        mass+=p
        funded=change(hand,take,give)
        risk+=p*any(covers(funded,COSTS[k]) and not covers(hand,COSTS[k]) for k in goal)
    x=(1.,float(city),float(settlement),yield_gain,max(0.,1-view.turn/100.),float(excess),
       min(sum(after),12)/12,view.scores[view.seat]/9,min(9,view.scores[rival])/9,risk/mass if mass else 0.)
    return a,x


class InvestmentBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,coeff,floor,max_turn):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.invest_coeff=coeff
        self.invest_floor=floor
        self.invest_max_turn=max_turn
        self.invest_approved=None

    def choose(self,view):
        if not self.invest_max_turn or view.turn>self.invest_max_turn or view.phase!="main":
            self.invest_approved=None
            return super().choose(view)
        if self.invest_approved:
            if self.invest_approved==(view.turn,view.offer) and Action("confirm") in view.actions:
                self.invest_approved=None
                return Action("confirm")
            self.invest_approved=None
        original=super().choose(view)
        if original.kind not in ("reject","cancel","counter"):
            return original
        case=qualifying(self,view)
        if case is None:return original
        action,x=case
        if sum(w*v for w,v in zip(self.invest_coeff,x))<=self.invest_floor:return original
        if action.kind=="accept":
            self.invest_approved=(view.turn,view.offer)
        return action


def read_invest(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor","max_turn"}:
        raise ValueError("Invalid investment fields")
    w=raw["weights"]
    if not isinstance(w,(tuple,list)) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid investment weights")
    floor,turn=raw["floor"],raw["max_turn"]
    if type(floor) not in (int,float) or not isfinite(floor) or abs(floor)>2 or type(turn) is not int or not 0<=turn<=300:
        raise ValueError("Invalid investment limits")
    return tuple(w),floor,turn


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-investment-v1":
        return older(seed,seat,config)
    return InvestmentBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_counter(config["counteroffer"]),
                         read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                         read_defense(config["trade_defense"]),*read_invest(config["trade_investment"]))
