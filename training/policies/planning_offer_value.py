"""Use paired game outcomes to choose between a positive quote and keeping cards."""
from math import isfinite
from planning_offer_response import candidates,quote_data,sigmoid,FEATURES as RESPONSE_FEATURES
from planning_trade_defense import DefenseBot,active_seat,policy as older,read_defense
from planning_cards import read_cards
from planning_counteroffer import possible_builds,read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_premium import read_premium
from planning_v2 import parameters
from resource_tracker import change
from simulator import Action,COSTS,covers,longest_road
from weighted_bot import build_deficit,position_build_objectives

KINDS=("road","settlement","city","buy","end")
FEATURES=("offer","afford","close","close_value","price","close_price","close_point",
          "close_buy","close_reserve_loss","gift_point_risk","gift_leader_risk",
          "offer_early","offer_hand_large","offer_current_build",
          "close_growth","close_late","road","settlement","city","buy","end",
          "build_early","build_late","save_late","save_large_hand")

def features(bot,v,a,response,goals):
    early=max(0.,1.-v.turn/80.)
    late=float(v.scores[v.seat]>=7 or max(v.scores)>=8)
    large=max(0.,min(1.,(sum(v.hand)-7)/6.))
    current=any(k in possible_builds(v,v.seat) and covers(v.hand,COSTS[k]) for k in ("city","settlement"))
    if a.kind!="offer":
        built=float(a.kind in ("city","settlement"))
        saved=float(a.kind=="end")
        return (0.,)*16+tuple(float(a.kind==k) for k in KINDS)+(built*early,built*late,saved*late,saved*large)
    coords=quote_data(bot,v,a)
    if coords is None:
        return None
    afford,x=coords
    rival,give,take=a.args
    close=afford*sigmoid(sum(w*t for w,t in zip(response,x)))
    after=change(v.hand,give,take)
    benefit=max(-2.,min(4.,bot.own_value(v,rival,give,take)))/4.
    price=(sum(take)-1)/2.
    point=lost=buy=0.
    for k,_ in goals:
        before,now=covers(v.hand,COSTS[k]),covers(after,COSTS[k])
        if k in ("settlement","city"):
            point=max(point,float(now and not before))
            lost=max(lost,float(before and not now))
        elif k=="buy":
            buy=max(buy,float(now and not before))
    goal_value=lambda h: max((w/(1+build_deficit(h,COSTS[k]))**2 for k,w in goals),default=0.)
    growth=max(-1.,min(1.,(goal_value(after)-goal_value(v.hand))/3.))
    risk=afford*x[7]
    if v.scores[rival]>=8 and x[7]>.20:
        return None
    return (1.,afford,close,close*benefit,price,close*price,close*point,close*buy,close*lost,
            risk,risk*float(v.scores[rival]>=7),early,large,float(current),
            close*growth,close*late)+(0.,)*9


def options(bot,v,anchor,response):
    """Only intervene at an existing proactive offer; never touch responses or wins."""
    if (v.phase!="main" or v.offer is not None or active_seat(v)!=v.seat or
        anchor.kind!="offer" or v.scores[v.seat]>=9 or anchor.args[0] is None):
        return []
    goals=tuple((k,w) for k,w in position_build_objectives(v.buildings,v.roads,v.seat)
                if k!="buy" or v.development_remaining)
    x=features(bot,v,anchor,response,goals)
    if x is None:
        return []
    base=list(DefenseBot.offers(bot,v))
    out=[]
    for b,(score,prior) in candidates(bot,v,base).items():
        if b==anchor:
            continue
        rival,give,take=b.args
        if rival is None or bot.own_value(v,rival,give,take)<=0:
            continue
        y=features(bot,v,b,response,goals)
        if y is not None:
            out.append((b,tuple(t-s for t,s in zip(y,x)),float(prior)*.15+score+y[2]))
    ordinary=[b for b in v.actions if b.kind in KINDS]
    if ordinary:
        road_lengths=(tuple(longest_road(v.buildings,v.roads,p) for p in range(4))
                      if bot.weights.road_race and any(b.kind=="road" for b in ordinary) else None)
        # Rescore only the best legal non-trade move; no speculative or hidden actions.
        b=max(ordinary,key=lambda k:bot.score(v,k,road_lengths))
        y=features(bot,v,b,response,goals)
        out.append((b,tuple(t-s for t,s in zip(y,x)),0.))
    return out


def read_value(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","response_prior","floor"}:
        raise ValueError("Invalid offer-value checkpoint")
    def vec(k,n):
        x=cfg[k]
        if not isinstance(x,list) or len(x)!=n or any(type(t) not in (float,int) or not isfinite(t) or abs(t)>25 for t in x):
            raise ValueError("Invalid "+k)
        return tuple(x)
    f=cfg["floor"]
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5:
        raise ValueError("Invalid floor")
    return vec("weights",len(FEATURES)),vec("response_prior",len(RESPONSE_FEATURES)),f


class OfferValueBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,response,floor):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.value_weights,self.response_prior,self.value_floor=weights,response,floor

    def choose(self,v):
        before=self.last_offer
        a=super().choose(v)
        alternatives=options(self,v,a,self.response_prior)
        if not alternatives:
            return a
        ranked=[(sum(w*z for w,z in zip(self.value_weights,d)),prior,b) for b,d,prior in alternatives]
        delta,_,action=max(ranked,key=lambda item:item[:2])
        if delta<=self.value_floor:
            return a
        if action.kind!="offer":
            # Only an actual offer uses the per-turn allowance.
            self.last_offer=before
        return action


def policy(seed,seat,config):
    if config.get("architecture")!="planning-offer-value-v1":
        return older(seed,seat,config)
    return OfferValueBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_counter(config["counteroffer"]),
                         read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                         read_defense(config["trade_defense"]),*read_value(config["offer_value"]))
