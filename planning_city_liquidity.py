"""Preserve city liquidity only when a legal elective buy overlaps the city reserve."""
from collections import Counter
from functools import lru_cache
from math import isfinite
from planning_build_pair import roll_outcomes
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,read_cards,
    read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_v2 import production
from resource_tracker import change
from simulator import Action,COSTS
from weighted_bot import build_deficit

ARCH="planning-city-liquidity-v1"
BUY=Action("buy")
END=Action("end")
ARMS=("reference","reserve")
FEATURES=("bias","probability_difference","reserve_probability","postbuy_probability",
          "own_wheat_rate","own_ore_rate","reserve_wheat","reserve_ore","safe_hand",
          "own_points","leader_points","knights_held","army_distance","settlements","development_left",
          "co_production","after_buy_safe","turn")


@lru_cache(maxsize=8192)
def forecast(dice, wheat_gap, ore_gap):
    # Four non-seven rolls with a fixed board/bank receipt distribution.
    # Missing mass means a seven intervened; it is not silently renormalized.
    mass={(wheat_gap,ore_gap):1.}
    for _ in range(4):
        nxt=Counter()
        for (w,o),p in mass.items():
            for weight, dw,do in dice:
                nxt[max(0,w-dw),max(0,o-do)]+=p*weight/36.
        mass=nxt
    return mass[0,0]


@lru_cache(maxsize=8192)
def public_dice(board,b,robber,p,bank):
    mass=Counter()
    for weight,g,left in roll_outcomes(board,b,robber,p,bank):
        mass[g[3],g[4]]+=weight
    return tuple((m,w,o) for (w,o),m in sorted(mass.items()))


def eligible(bot,v,a,queued):
    return (not queued and not bot.last_certificate and not bot.last_winning_quote and
            a==BUY and v.phase=="main" and v.offer is None and END in v.actions and
            v.scores[v.seat]<8 and max(v.scores)<9 and (v.seat,1) in v.buildings and
            v.buildings.count((v.seat,2))<4 and 1<=build_deficit(v.hand,COSTS["city"])<=3)


def encode(v):
    seat=v.seat
    next_hand=change(v.hand,give=COSTS["buy"])
    next_bank=change(v.bank,take=COSTS["buy"])
    orig=public_dice(v.board,v.buildings,v.robber,seat,v.bank)
    next_dice=public_dice(v.board,v.buildings,v.robber,seat,next_bank)
    cost=COSTS["city"]
    def can(h,d):return forecast(d,max(0,cost[3]-h[3]),max(0,cost[4]-h[4]))
    hold=can(v.hand,orig)
    buy=can(next_hand,next_dice)
    income=production(v.board,v.buildings,v.robber)[seat]
    k=sum(a=="knight" for a,_ in v.development)
    army=max(3,1+max(n for i,n in enumerate(v.knights_played) if i!=seat))-v.knights_played[seat]-k
    return (1.,hold-buy,hold,buy,income[3],income[4],min(1.2,v.hand[3]/2),min(1.2,v.hand[4]/3),
            float(sum(v.hand)<=7),v.scores[seat]/8,max(v.scores)/8,min(4,k)/4,max(0,army)/5,
            v.buildings.count((seat,1))/5,v.development_remaining/25,
            sum(m for m,w,o in orig if w and o)/36,float(sum(next_hand)<=7),min(100,v.turn)/100)


def configure(c):
    if not isinstance(c,dict) or set(c)!={"weights","floor"}:
        raise ValueError("Invalid city liquidity config")
    w,f=c["weights"],c["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES)
            or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w)
            or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid city liquidity coefficients")
    return tuple(w),f


class CityLiquidityBot(WinningOfferBot):
    def __init__(self,*args,offer,liquidity):
        super().__init__(*args,offer=offer)
        self.liquidity=liquidity
        self.last_reserve=()

    def choose(self,v):
        self.last_reserve=()
        queued=bool(self.cert_queue)
        a=super().choose(v)
        w,f=self.liquidity
        if any(w) and eligible(self,v,a,queued):
            x=encode(v)
            if sum(p*q for p,q in zip(w,x))>f:
                self.last_reserve=(a,END,x[1])
                return END
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return CityLiquidityBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),liquidity=configure(cfg["city_liquidity"]))
