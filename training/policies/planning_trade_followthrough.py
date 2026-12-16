"""Learn when a single balanced retry creates a useful build."""
from math import isfinite
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot,read_monopoly
from planning_snake import read_snake
from planning_trade_premium import policy as older,read_premium
from planning_trade_retry import RetryBot,TradeRetry
from planning_v2 import parameters
from resource_tracker import change
from simulator import COSTS,covers
from weighted_bot import position_build_objectives

FEATURES=("intercept","base_trade_score","affordability","own_point_build","own_development_purchase",
          "own_finish","rival_point_build","rival_finish","asked_resource_before","own_cards_at_risk")


def targets(view,seat):
    return tuple(k for k,w in position_build_objectives(view.buildings,view.roads,seat)
                 if k in ("settlement","city") and w>=4)


def newly_pays(hand,after,kinds):
    return any(not covers(hand,COSTS[k]) and covers(after,COSTS[k]) for k in kinds)


def public_features(bot,view,score,action,rejected):
    rival,give,take=action.args
    after=change(view.hand,give,take)
    own_point=newly_pays(view.hand,after,targets(view,view.seat))
    own_buy=bool(view.development_remaining and newly_pays(view.hand,after,("buy",)))
    probability=rival_point=rival_finish=0.
    rival_targets=targets(view,rival)
    for hand,p in bot.beliefs(rival).items():
        if not covers(hand,take):continue
        probability+=p
        if newly_pays(hand,change(hand,take,give),rival_targets):
            rival_point+=p
            if view.scores[rival]>=8:
                rival_finish+=p*(1. if view.scores[rival]>=9 else .45)
    return (1.,min(4.,max(0.,score)),probability,probability*own_point,probability*own_buy,
            probability*own_point*(view.scores[view.seat]>=9),rival_point,rival_finish,
            float(all(x<=y for x,y in zip(take,rejected.take))),float(sum(view.hand)>7))


def retry_options(bot,view):
    quote=bot.failed_quote
    if quote is None:return
    for score,a in MonopolyBot.offers(bot,view):
        target,give,take=a.args
        if target==quote.target and give==quote.give and sum(give)==sum(take)==1 and score>0:
            yield score,a,public_features(bot,view,score,a,quote)


class FollowthroughBot(RetryBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,weights,gain,floor):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,TradeRetry(0,1 if gain else 0,0))
        self.follow_weights=weights
        self.follow_gain=gain
        self.follow_floor=floor

    def offers(self,view):
        if not self.retry_context:
            yield from super().offers(view)
            return
        for base,a,x in retry_options(self,view):
            value=sum(u*v for u,v in zip(self.follow_weights,x))
            if value>=self.follow_floor:
                # Rank with the learned differential, while retaining the
                # original scale of a comparable balanced offer.
                yield base+self.follow_gain*value,a


def load_follow(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","gain","floor"}:raise ValueError("Invalid followthrough fields")
    w=raw["weights"]
    if not isinstance(w,(list,tuple)) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid counterfactual weights")
    gain,floor=raw["gain"],raw["floor"]
    if type(gain) not in (int,float) or not isfinite(gain) or not 0<=gain<=10:raise ValueError("Invalid gain")
    if type(floor) not in (int,float) or not isfinite(floor) or abs(floor)>.5:raise ValueError("Invalid floor")
    return tuple(w),gain,floor


def policy(seed,seat,config):
    if config.get("architecture")!="planning-trade-followthrough-v1":
        return older(seed,seat,config)
    return FollowthroughBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                            read_cards(config["cards"]),read_counter(config["counteroffer"]),
                            read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                            *load_follow(config["trade_followthrough"]))
