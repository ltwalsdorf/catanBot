"""Do not subsidize a near-winner without a larger immediate return."""
from math import isfinite
from planning_cards import read_cards
from planning_counteroffer import change_in_finish,possible_builds,read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,payer_bundles,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from resource_tracker import change
from simulator import Action,COSTS,covers

FEATURES=("bias","new_rival_build","rival_can_build_after","near_winner",
          "potential_hidden_point","rival_first","risk_times_turn_order",
          "own_new_point","own_development","own_value","card_profit","scarce_gift",
          "leader_gain","belief_support","ordinary_accept")


def timing(active,seat,rival):
    return (rival-active)%4 < (seat-active)%4


def assessment(bot,view,original):
    if view.phase!="main" or not view.offer or original.kind not in ("accept","confirm"):
        return None
    rival,give,take=payer_bundles(view.offer,view.seat)
    vp=view.scores[rival]
    active=active_seat(view)
    if vp<6 or vp<max(view.scores)-2 or not covers(view.hand,give):
        return None
    rival_goals=possible_builds(view,rival)
    if not rival_goals:
        return None
    own_after=change(view.hand,give,take)
    own_point=change_in_finish(view.hand,own_after,possible_builds(view,view.seat))
    if view.seat==active and own_point and view.scores[view.seat]>=9:
        return None
    decline=Action("reject" if original.kind=="accept" else "cancel")
    if decline not in view.actions:
        return None
    mass=threat=ready=0.
    for hand,p in bot.beliefs(rival).items():
        if not covers(hand,take):
            continue
        mass+=p
        updated=change(hand,take,give)
        threat+=p*change_in_finish(hand,updated,rival_goals)
        ready+=p*any(covers(updated,COSTS[k]) for k in rival_goals)
    if mass<.001:
        return None
    threat/=mass
    ready/=mass
    gain=min(1.,(vp-6)/3)
    first=float(timing(active,view.seat,rival))
    hidden=min(2,view.development_sizes[rival])/2 if vp==8 else 0.
    own_buy=bool(view.development_remaining and covers(own_after,COSTS["buy"]) and not covers(view.hand,COSTS["buy"]))
    own=min(5.,max(-5.,bot.own_value(view,rival,give,take)))/5
    resources=production(view.board,view.buildings,view.robber)[rival]
    scarcity=sum(n*max(0.,.25-resources[r]) for r,n in enumerate(give))
    return decline,(1.,threat,ready,float(vp>=9),hidden,first,threat*first,
                    float(own_point),float(own_buy),own,(sum(take)-sum(give))/3,
                    scarcity,threat*gain,min(1.,mass),float(original.kind=="accept"))


class LeaderBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,floor,mode):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.leader_weights,self.leader_floor,self.leader_mode=weights,floor,mode

    def choose(self,view):
        original=super().choose(view)
        case=assessment(self,view,original)
        if case is None:
            return original
        decline,x=case
        if self.leader_mode=="learn":
            risk=sum(c*v for c,v in zip(self.leader_weights,x))
        elif self.leader_mode=="nine":
            risk=x[1]*x[3]*(1. if x[5] else .65)*(.55 if x[7] else 1.)
        else:
            risk=x[1]*max(x[3],.65*x[4],.20)*(.85+.15*x[5])*(.50 if x[7] else 1.)
        return decline if risk>self.leader_floor else original


def read_leader(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor","mode"}:
        raise ValueError("Invalid leader response fields")
    w,f,m=raw["weights"],raw["floor"],raw["mode"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid leader response coefficients")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2 or m not in ("learn","nine","threat"):
        raise ValueError("Invalid leader response limits")
    return tuple(w),f,m


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-leader-v1":
        return older(seed,seat,config)
    return LeaderBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                     read_cards(config["cards"]),read_counter(config["counteroffer"]),
                     read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                     read_defense(config["trade_defense"]),*read_leader(config["trade_leader"]))
