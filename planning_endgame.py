"""Learn corrections for late turns from full paired continuation outcomes."""
from math import isfinite

from planning_cards import read_cards
from planning_main import FEATURES as BASE_FEATURES, KINDS, features as base_features
from planning_snake import read_snake
from planning_snake_cards import SnakeCardBot, policy as older_policy
from planning_v2 import parameters, production
from simulator import COSTS, bank_rate, SEATS, longest_road
from weighted_bot import build_deficit, build_objectives


EXTRAS=("after_best_deficit","late_leader","time_to_next_build","deck_points",
        "road_award_pressure","end_own_discard_risk","reserve_target","close_now","danger_pass")
FEATURES=BASE_FEATURES+tuple(f"late:{k}:{f}" for k in KINDS for f in EXTRAS)
ZERO_EXTRA=(0.,)*len(EXTRAS)


def eligible(view,minimum):
    if view.phase!="main" or view.offer:
        return False
    own=view.scores[view.seat]
    return own>=minimum and max(view.scores)>=7


def features(bot,view,a,road_lengths=None):
    if a.kind not in KINDS:
        return (0.,)*len(FEATURES)
    own=view.scores[view.seat]
    rival=max((view.scores[i] for i in SEATS if i!=view.seat),default=0)
    hand=list(view.hand)
    if a.kind in COSTS:
        hand=[v-d for v,d in zip(hand,COSTS[a.kind])]
    elif a.kind=="bank":
        g,t=a.args
        hand[g]-=bank_rate(view.board.ports,view.buildings,view.seat,g)
        hand[t]+=1
    prod=production(view.board,view.buildings,view.robber)[view.seat]
    best=[]
    for k,value in build_objectives(view):
        if k not in ("settlement","city") or value<4:
            continue
        if k==a.kind and ((k=="city" and (view.buildings.count((view.seat,2))==3 or view.buildings.count((view.seat,1))==1))
                          or (k=="settlement" and view.buildings.count((view.seat,1))==4)):
            continue
        cost=COSTS[k]
        best.append((build_deficit(tuple(hand),cost),max(max(0,b-h)/(.13+p) for b,h,p in zip(cost,hand,prod))))
    distance=min((x for x,_ in best),default=5)
    wait=min((x for _,x in best),default=16)
    held=sum(k=="point" for k,_ in view.development)
    unknown=view.development_remaining+sum(view.development_sizes[i] for i in SEATS if i!=view.seat)
    deck=(5-held)/max(1,unknown) if a.kind=="buy" else 0.
    road=0.
    if a.kind=="road" and own>=7:
        counts=road_lengths or tuple(longest_road(view.buildings,view.roads,i) for i in SEATS)
        road=min(1,bot.road_race_bonus(view,a.args[0],counts)/5)
    next_s=(view.seat+1)%4
    extra=(min(5,distance)/5,max(0,rival-6)/4,min(16,wait)/16,deck,road,
           int(a.kind=="end" and sum(hand)>7),
           (own>=8)*(distance<=1),int(own>=8 and a.kind in ("city","settlement")),
           int(a.kind=="end")*max(0,view.scores[next_s]-6)/4)
    idx=KINDS.index(a.kind)
    return base_features(bot,view,a)+ZERO_EXTRA*idx+extra+ZERO_EXTRA*(len(KINDS)-idx-1)


def parse_value(x):
    if not isinstance(x,dict) or set(x)!={"weights","scale","minimum"}:
        raise ValueError("Invalid endgame model fields")
    w,s,m=x["weights"],x["scale"],x["minimum"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(v) not in (int,float) or not isfinite(v) or abs(v)>5 for v in w):
        raise ValueError("Invalid endgame model weights")
    if type(s) not in (int,float) or not isfinite(s) or not 0<=s<=60 or type(m)!=int or not 5<=m<=9:
        raise ValueError("Invalid endgame model scale or threshold")
    return tuple(w),s,m


class EndgameBot(SnakeCardBot):
    def __init__(self,seed,seat,base,snake,cards,value):
        super().__init__(seed,seat,base,snake,cards)
        self.w_end,self.scale_end,self.minimum_end=value

    def score(self,view,a,road_lengths=None):
        score=super().score(view,a,road_lengths)
        if self.scale_end and a.kind in KINDS and score<100 and eligible(view,self.minimum_end):
            adjust=self.scale_end*sum(w*f for w,f in zip(self.w_end,features(self,view,a,road_lengths)))
            score+=max(-4.2,min(4.2,adjust))
        return score


def policy(seed,seat,config):
    if config.get("architecture")!="planning-endgame-v1":
        return older_policy(seed,seat,config)
    return EndgameBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                      read_cards(config["cards"]),parse_value(config["endgame"]))
