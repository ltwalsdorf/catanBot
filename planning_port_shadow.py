"""Give surplus cards their local buying power without double-spending them."""
from functools import lru_cache
from math import isfinite
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import build_objectives

ARCH="planning-port-shadow-v1"
KEYS=("blend","scarcity","expense","depth","all_rates","allow_robber")
FEATURES=("weighted_deficit","reservable_maritime_credits","resource_liquidity")

def configure(c):
    if not isinstance(c,dict) or set(c)!=set(KEYS):
        raise ValueError("Invalid port shadow weighting")
    b,s,p,d,a,e=(c[k] for k in KEYS)
    if (any(type(x) not in (float,int) or not isfinite(x) for x in (b,s,p))
        or not 0<=b<=1 or not 0<=s<=.65 or not .1<=p<=.8
        or type(d) is not int or d not in (1,2) or type(a) is not bool or type(e) is not bool):
        raise ValueError("Invalid port shadow settings")
    return b,s,p,d,a,e

@lru_cache(maxsize=8192)
def prices(board,buildings,robber,seat,scarcity):
    y=production(board,buildings,robber)[seat]
    # Keep prices on an absolute, bounded scale. A distant zero-pip input is
    # more urgent than one likely to arrive, but the difference is limited.
    weight=tuple(round(1+scarcity*max(-.50,min(.85,(.23-p)/.25)),3) for p in y)
    return weight,tuple(bank_rate(board.ports,buildings,seat,r) for r in range(5))

@lru_cache(maxsize=32768)
def deficit(hand,cost,bank,weights,rates,expense,depth,allow_all):
    """Reserve cost cards first; each purchase uses distinct surplus cards.

    Only listed stock can fund a missing resource. Marginal expense keeps a
    convertible hand inferior to the equivalent already spendable hand.
    """
    gaps=[max(0,c-h) for h,c in zip(hand,cost)]
    need=sum(w*m for m,w in zip(gaps,weights))
    if not need:
        return 0.
    buys=sorted((weights[r] for r,n in enumerate(gaps) for _ in range(min(bank[r],n))),reverse=True)
    sales=[]
    for r,(h,c,rate) in enumerate(zip(hand,cost,rates)):
        spare=max(0,h-c)
        if rate<=3 or allow_all:
            for _ in range(min(depth,spare//rate)):
                sales.append(expense*(rate-1)*weights[r]/2+.095)
    return need-sum(max(0,w-fee) for w,fee in zip(buys[:depth],sorted(sales)))

@lru_cache(maxsize=32768)
def liquid_progress(hand,goals,bank,weights,rates,expense,depth,allow_all):
    progress=max((w/(1+deficit(hand,COSTS[k],bank,weights,rates,expense,depth,allow_all))**2
                  for k,w in goals),default=0.)
    # Identical accumulation bonus keeps trade profit a question of spending
    # power, not a blanket subsidy for saving the type attached to a port.
    return progress+.12*sum(min(n,3) for n in hand)

class PortShadowBot(WinningOfferBot):
    def __init__(self,*args,offer,port_shadow):
        super().__init__(*args,offer=offer)
        self.port_shadow=port_shadow
        self.shadow_calls=0
        self.changed_values=0
        self.last_shadow_delta=0.
        self.shadow_off=False

    def build_progress(self,v,hand):
        old=super().build_progress(v,hand)
        blend,scarcity,expense,depth,all_rates,allow_robber=self.port_shadow
        if (self.shadow_off or not blend or v.scores[v.seat]>=8 or max(v.scores)>=9 or
            (v.phase!="main" and not (allow_robber and v.phase=="robber"))):
            return old
        w,r=prices(v.board,v.buildings,v.robber,v.seat,scarcity)
        goals=build_objectives(v)
        stock=tuple(min(depth,x) for x in v.bank)
        estimate=liquid_progress(hand,goals,stock,w,r,expense,depth,all_rates)
        self.shadow_calls+=1
        d=estimate-old
        self.changed_values+=abs(d)>1e-8
        self.last_shadow_delta=d
        return old+blend*d

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return PortShadowBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),port_shadow=configure(cfg["port_shadow"]))
