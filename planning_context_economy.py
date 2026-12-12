"""Apply a fitted economic weighting in public, pre-finish game contexts."""
from dataclasses import replace
from math import isfinite
from planning_v2 import production
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer
from simulator import Action,COSTS
from weighted_bot import build_deficit,build_objectives

FIELDS=("setup","recover","established","city","trade_stock")
FACTOR_LIMIT=1.75
ARCH="planning-context-economy-v1"


def clamp(x,lo=0.,hi=1.):
    return max(lo,min(hi,x))


def features(v):
    """Only the acting seat's hand, public production and the turn phase."""
    if v.phase.startswith("setup"):
        return 1.,0.,0.,0.,0.
    mine=production(v.board,v.buildings,v.robber)[v.seat]
    total=sum(mine)
    breadth=sum(min(1.,x/.19) for x in mine)/5
    weak=.60*clamp((1.6-total)/.95)+.40*(1.-breadth)
    need=1.-weak
    goals=dict(build_objectives(v))
    city=0.
    if "city" in goals:
        city=(1./(1+build_deficit(v.hand,COSTS["city"])))*(1. if goals.get("settlement",0.)<4 else .7)
    stock=clamp((sum(v.hand)-4)/6)
    return 0.,weak,need,city,stock


def permitted(v):
    if v.offer is not None:return False
    if v.phase in ("setup_settlement","setup_road"):return True
    own=v.scores[v.seat]
    return v.phase=="main" and (own<6 or own==6 and Action("knight") not in v.actions)


def read_context(c):
    if not isinstance(c,dict) or set(c)!={"knobs","warm"}:
        raise ValueError("Invalid context economy checkpoint")
    k=c["knobs"]
    if not isinstance(k,list) or len(k)!=len(FIELDS) or any(type(x) not in (float,int) or not isfinite(x) or not -1.25<=x<=2.0 for x in k):
        raise ValueError("Invalid context economy coefficients")
    return tuple(k),parameters(c["warm"])


class ContextEconomyBot(WinningOfferBot):
    def __init__(self,*args,offer,context_economy):
        super().__init__(*args,offer=offer)
        self.adaptive_gate,warm=context_economy
        root=self.policy
        self.economy_slots=[]
        for i in range(8):
            mix=i/4.
            p=replace(root,**{k:x+(getattr(warm,k)-x)*mix for k,x in vars(root).items()})
            weights=replace(self.weights,production=p.production,diversity=p.diversity,
                city_resources=p.city_resources,expansion=p.road_value,development=p.buy_value,
                trading=p.trade,robber_hand=p.robber,road_race=p.road_award,army_race=p.army)
            self.economy_slots.append((p,weights))
        self.last_economy_scale=0.

    def choose(self,v):
        self.last_economy_scale=0.
        if not self.adaptive_gate or self.cert_queue or not permitted(v):
            return super().choose(v)
        stage=features(v)
        x=clamp(sum(a*b for a,b in zip(stage,self.adaptive_gate)),0.,FACTOR_LIMIT)
        f=round(x*4)
        if not f:return super().choose(v)
        self.last_economy_scale=f/4.
        keep=self.policy,self.weights
        self.policy,self.weights=self.economy_slots[f]
        try:
            return super().choose(v)
        finally:
            self.policy,self.weights=keep


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    gate,warm=read_context(cfg["context_economy"])
    root=parameters(cfg["parameters"])
    if any(not 0<=x+(getattr(warm,k)-x)*FACTOR_LIMIT<=8 for k,x in vars(root).items()):
        raise ValueError("Context economy exceeds valid planning bounds")
    return ContextEconomyBot(seed,seat,root,read_snake(cfg["snake"]),read_cards(cfg["cards"]),
        read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
        read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),offer=read_offer(cfg["winning_offer"]),
        context_economy=(gate,warm))
