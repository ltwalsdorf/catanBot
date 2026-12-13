"""Learn the marginal value of buying a development card from paired continuations."""
from collections import Counter
from math import isfinite

from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_deck_race import army_reward, unknown_deck
from planning_monopoly import MonopolyBot, policy as earlier, read_monopoly
from planning_snake import read_snake
from planning_v2 import parameters, production
from simulator import COSTS
from weighted_bot import build_deficit, position_build_objectives

FEATURES=("bias","points","leader","lag","point_draw","winning_draw","army_progress",
          "roads_draw","plenty_draw","monopoly_draw","occupied_hand","deck","income",
          "ore_wheat","road_income","city_delay","settlement_delay","affordable_points",
          "position_stalled","reserve_discount")


def features(view,played):
    seat=view.seat
    own=view.scores[seat]
    lead=max(n for i,n in enumerate(view.scores) if i!=seat)
    unseen=unknown_deck(view,played)
    n=max(1,sum(unseen.values()))
    p=unseen["point"]/n
    income=production(view.board,view.buildings,view.robber)[seat]
    after=tuple(h-v for h,v in zip(view.hand,COSTS["buy"]))
    delays={}
    affordable=0
    for kind,weight in position_build_objectives(view.buildings,view.roads,seat):
        if kind not in ("city","settlement") or weight<4:
            continue
        need=build_deficit(view.hand,COSTS[kind])
        affordable+=not need
        delay=sum((max(0,c-x)-max(0,c-y))/(1+5*rate)
                  for c,x,y,rate in zip(COSTS[kind],after,view.hand,income))
        delays[kind]=delay/(1+need)
    return (1.,(own-2)/7,(lead-2)/7,(lead-own)/7,p,p*(own==9),
            army_reward(view,unseen,min(income[2:]),3),
            *(unseen[k]/n for k in ("roads","plenty","monopoly")),
            min(1,len(view.development)/5),view.development_remaining/25,
            min(1.5,sum(income)),min(income[3:]),min(income[:2]),
            delays.get("city",0.),delays.get("settlement",0.),affordable/2,
            float("settlement" not in delays),float(7<sum(view.hand)<=10))


def read_buy_fit(payload):
    if not isinstance(payload,dict) or set(payload)!={"weights","scale"}:
        raise ValueError("Invalid buy rollout model")
    w,s=payload["weights"],payload["scale"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>5 for x in w):
        raise ValueError("Invalid buy rollout coefficients")
    if type(s) not in (int,float) or not isfinite(s) or not 0<=s<=60:
        raise ValueError("Invalid buy rollout scale")
    return tuple(w),s


class BuyRolloutBot(MonopolyBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly,buy):
        super().__init__(seed,seat,base,snake,cards,trade,monopoly)
        self._buy_weights,self._buy_scale=buy
        self._played=Counter()

    def observe(self,view):
        super().observe(view)
        for e in view.events:
            if e.kind=="development":
                self._played[e.data[1]]+=1

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        if action.kind!="buy" or not self._buy_scale:
            return base
        gain=sum(x*w for x,w in zip(features(view,self._played),self._buy_weights))
        return base+max(-7,min(7,gain*self._buy_scale))


def policy(seed,seat,config):
    if config.get("architecture")!="planning-buy-rollouts-v1":
        return earlier(seed,seat,config)
    return BuyRolloutBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                         read_cards(config["cards"]),read_counter(config["counteroffer"]),
                         read_monopoly(config["monopoly"]),read_buy_fit(config["buy_fit"]))
