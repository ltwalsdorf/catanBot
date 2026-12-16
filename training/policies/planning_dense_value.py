"""Small afterstate evaluator fitted on dense ordinary-game trajectories."""
from dataclasses import replace
from functools import lru_cache
from math import exp,isfinite
from board import INCIDENT,NEIGHBORS
from planning_certified_finish import initial,advance,score
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import build_deficit

ARCH="planning-dense-value-v1"
KINDS=("city","settlement","road","bank")
FEATURES=("bias","turn","self_points","lead","other_mean_points","lead_x_turn","lead_square_signed",
          "self_points_turn","hand_mass","over_seven","town_cost","city_cost","deck_cost",
          "income","income_advantage","income_health","road_supply_rate","city_supply_rate",
          "road_count","site_open","ports","knight_count","development_stock","concealed_cards",
          "robber_on_income","town_cost_x_open","hand_x_income","lead_x_income",
          "expected_late_hand","ready_point","port_x_rate","own_road_award","rival_road_award")
DIM=len(FEATURES)
COMMON=8


@lru_cache(maxsize=8192)
def board_factors(board,b,r,robber,p):
    rates=production(board,b,robber)
    hand_rates=rates[p]
    open_=b.count((p,1))<5 and any(x is None and all(b[j] is None for j in NEIGHBORS[i])
                 and any(r[e]==p for e in INCIDENT[i]) for i,x in enumerate(b))
    port=1-min(bank_rate(board.ports,b,p,k) for k in range(5))/4
    raw=production(board,b,None)[p]
    return (sum(hand_rates),sum(hand_rates)-max(sum(rates[q]) for q in range(4) if q!=p),
            sum(x>=.075 for x in hand_rates)/5,min(hand_rates[:2]),min(hand_rates[3:5]),
            float(open_),port,max(0.,sum(raw)-sum(hand_rates)),b.count((p,1))>0 and b.count((p,2))<4)


def state_vector(v,x):
    p=v.seat
    t=min(2.,v.turn/110)
    sp=score(x,p)/10
    rivals=[(v.scores[q]+2*(x.road_holder==q)-2*(v.road_award==q))/10 for q in range(4) if q!=p]
    lead=sp-max(rivals)
    income,inc_edge,health,road_rate,city_rate,site,port,robbed,can_city=board_factors(v.board,x.buildings,x.roads,v.robber,p)
    h=x.hand
    mass=min(18,sum(h))/12
    tc=1/(1+build_deficit(h,COSTS["settlement"])) if site else 0.
    cc=1/(1+build_deficit(h,COSTS["city"])) if can_city else 0.
    dc=1/(1+build_deficit(h,COSTS["buy"])) if v.development_remaining else 0.
    return (1.,t,sp,lead,sum(rivals)/3,lead*t,lead*abs(lead),sp*t,mass,max(0.,mass-7/12),
            tc,cc,dc,income,inc_edge,health,road_rate,city_rate,x.roads.count(p)/15,site,port,
            v.knights_played[p]/7,v.development_remaining/25,min(9,len(v.development))/7,
            robbed,tc*site,mass*income,lead*income,mass*t,float(max(tc,cc)==1),port*income,
            float(x.road_holder==p),float(x.road_holder not in (None,p)))


def sigmoid(x):
    return 1/(1+exp(-max(-16.,min(16.,x))))


def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","mix","margin"}:
        raise ValueError("Incorrect dense-value checkpoint")
    w,m,g=(raw[k] for k in ("weights","mix","margin"))
    if (not isinstance(w,(list,tuple)) or len(w)!=DIM or
        any(type(x) not in (int,float) or not isfinite(x) or abs(x)>100 for x in w) or
        any(type(x) not in (int,float) or not isfinite(x) for x in (m,g)) or not 0<=m<=18 or not 0<=g<=.5):
        raise ValueError("Incorrect dense-value range")
    return tuple(w),m,g


def candidates(bot,v,anchor):
    old=bot.score(v,anchor)
    if old>=100:return ()
    grouped={}
    for a in v.actions:
        if a==anchor or a.kind not in KINDS:continue
        if anchor.kind in ("city","settlement") and a.kind not in ("city","settlement"):continue
        margin=bot.score(v,a)-old
        if -2.25<=margin and margin+old<100:grouped.setdefault(a.kind,[]).append((margin,a))
    return tuple(pair for ordered in grouped.values() for pair in sorted(ordered,key=lambda v:-v[0])[:2])


class DenseValueBot(WinningOfferBot):
    def __init__(self,*args,offer,dense):
        super().__init__(*args,offer=offer)
        self.dense=dense
        self.dense_info=None
        self.dense_off=False
        self.dense_turn=None

    def choose(self,v):
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.dense_info=None
        if (self.dense_off or locked or self.last_certificate or self.last_winning_quote or self.dense_turn==v.turn
            or a.kind not in KINDS or v.phase!="main" or v.offer is not None or v.seat!=active_seat(v)
            or not 14<=v.turn<165 or max(v.scores)>=9):
            return a
        choices=candidates(self,v,a)
        if not choices:return a
        w,m,floor=self.dense
        root=initial(v)
        def rate(k):
            return sigmoid(sum(x*y for x,y in zip(w,state_vector(v,advance(root,v.seat,v.board,k)))))
        base=rate(a)
        options=tuple((pair+m*(rate(k)-base),k) for pair,k in choices)
        gain,b=max(options,key=lambda row:row[0])
        if gain<=floor:b=a
        self.dense_info=(a,b,len(choices),gain)
        if b!=a:self.dense_turn=v.turn
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return DenseValueBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),dense=read(cfg["dense_value"]))
