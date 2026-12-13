"""Learn whether a legal port/bank conversion beats the current planner's choice."""
from itertools import combinations
from math import isfinite

from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from resource_tracker import change
from simulator import COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit,build_objectives

KINDS=("bank","buy","city","settlement","road","end")
FEATURES=KINDS+("hand_gain","gain_city","gain_settlement","gain_buy","gain_two_builds",
               "efficient_port","scarcity_swap","hand_mass","site","base_score",
               "late_bank","safe_bank","win_pressure_bank")


def context(view):
    kinds=tuple(k for k,v in build_objectives(view) if (k!="settlement" or v>=4)
                and (k!="buy" or view.development_remaining) and k!="road")
    return kinds,production(view.board,view.buildings,view.robber)[view.seat]


def converted(view,action):
    outgoing,incoming=action.args
    rate=bank_rate(view.board.ports,view.buildings,view.seat,outgoing)
    return change(view.hand,bundle([outgoing]*rate),bundle([incoming])),rate


def certain_win(bot,view):
    if view.phase!="main" or view.offer is not None or view.scores[view.seat]!=9:
        return None
    banks=[a for a in view.actions if a.kind=="bank"]
    if not banks:
        return None
    if any(a.kind in ("city","settlement") or
           (a.kind in ("road","knight") and bot.score(view,a)>=1000) for a in view.actions):
        return None
    goals=[k for k in context(view)[0] if k in ("city","settlement")]
    options=[]
    for a in banks:
        after,rate=converted(view,a)
        if any(covers(after,COSTS[k]) for k in goals):
            options.append((rate,-bot.build_progress(view,after),a.args,a))
    return min(options)[-1] if options else None


def features(bot,view,action,ctx):
    k=action.kind
    hand=view.hand
    goals,rates=ctx
    mass=sum(hand)
    if k=="bank":
        after,rate=converted(view,action)
        out,take=action.args
        scarcity=rates[out]-rates[take]
    elif k in COSTS:
        after,rate,scarcity=change(hand,give=COSTS[k]),4,0.
    else:
        after,rate,scarcity=hand,4,0.
    def gain(kind):
        if k==kind or kind not in goals:
            return 0.
        c=COSTS[kind]
        return (1+build_deficit(after,c))**-2-(1+build_deficit(hand,c))**-2
    def pairs(h):
        return max(((1+build_deficit(h,tuple(a+b for a,b in zip(COSTS[x],COSTS[y]))))**-2
                    for x,y in combinations(goals,2) if k not in (x,y)),default=0.)
    site=bot.site_value(view,action.args[0])/6 if k in ("city","settlement") else 0.
    rival=max(s for i,s in enumerate(view.scores) if i!=view.seat)
    return (*[float(k==z) for z in KINDS],
            (bot.build_progress(view,after)-bot.build_progress(view,hand))/5,
            gain("city"),gain("settlement"),gain("buy"),pairs(after)-pairs(hand),
            (4-rate)/2,scarcity,(sum(after)-mass)/4,site,
            max(-10.,min(10.,bot.score(view,action)))/5,
            view.scores[view.seat]/9 if k=="bank" else 0.,
            float(k=="bank" and mass>7 and sum(after)<=7),
            max(0.,(rival-5)/4) if k=="bank" else 0.)


def choices(bot,view,original):
    if view.phase!="main" or view.offer is not None or original.kind not in KINDS:
        return []
    banks=[a for a in view.actions if a.kind=="bank"]
    if not banks or (original.kind=="road" and bot.score(view,original)>=1000):
        return []
    if original.kind in ("city","settlement") and view.scores[view.seat]>=9:
        return []
    options=[a for a in banks if a!=original]
    if original.kind=="bank":
        options.extend(a for a in view.actions if a.kind in ("buy","end"))
        # Pick the inherited planner's best site for each immediate build.
        for k in ("road","city","settlement"):
            viable=(a for a in view.actions if a.kind==k)
            a=max(viable,key=lambda a:bot.score(view,a),default=None)
            if a is not None:
                options.append(a)
    return options


def read_bank(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor"}:
        raise ValueError("Invalid bank conversion fields")
    w,f=raw["weights"],raw["floor"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid bank conversion coefficients")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2:
        raise ValueError("Invalid bank conversion threshold")
    return tuple(w),f


class BankBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,floor):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.bank_weights=weights
        self.bank_floor=floor

    def choose(self,view):
        forced=certain_win(self,view)
        if forced is not None:
            return forced
        original=super().choose(view)
        if not any(self.bank_weights):
            return original
        alternatives=choices(self,view,original)
        if not alternatives:
            return original
        ctx=context(view)
        baseline=features(self,view,original,ctx)
        def uplift(action):
            x=features(self,view,action,ctx)
            return sum(w*(f-g) for w,f,g in zip(self.bank_weights,x,baseline))
        gain,_,chosen=max((uplift(a),-i,a) for i,a in enumerate(alternatives))
        return chosen if gain>self.bank_floor else original


def policy(seed,seat,config):
    if config.get("architecture")!="planning-bank-conversion-v1":
        return older(seed,seat,config)
    return BankBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                   read_cards(config["cards"]),read_counter(config["counteroffer"]),
                   read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                   read_defense(config["trade_defense"]),*read_bank(config["bank_conversion"]))
