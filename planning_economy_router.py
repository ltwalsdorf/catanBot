"""Choose one planning specialist after the actual snake settlements are known."""
from dataclasses import replace
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-economy-router-v1"
ROLES=("thin","road","city","balanced")
NAMES=("base","build","breadth","development","trade","routes")

def profile(v):
    # Ignore robber changes and current hand: only starting production chooses a role.
    r=tuple(round(x*36) for x in production(v.board,v.buildings,None)[v.seat])
    road=min(r[0],r[1])
    city=min(r[3],r[4])
    if sum(x>0 for x in r)<=3 or sum(r)<18:
        return "thin"
    if road>=max(3,city+2):
        return "road"
    if city>=max(3,road+2):
        return "city"
    return "balanced"

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"variants","mapping","stop_at"}:
        raise ValueError("Invalid economy router fields")
    v,m,s=raw["variants"],raw["mapping"],raw["stop_at"]
    if (not isinstance(v,dict) or not isinstance(m,dict) or set(m)!=set(ROLES) or
        set(v)-set(NAMES[1:]) or any(type(x) is not str or x not in {*v,"base"} for x in m.values()) or
        type(s) is not int or s not in (8,11)):
        raise ValueError("Invalid economy router settings")
    return {k:parameters(x) for k,x in v.items()},dict(m),s

def adjusted(w,p):
    return replace(w,production=p.production,diversity=p.diversity,city_resources=p.city_resources,
        expansion=p.road_value,development=p.buy_value,trading=p.trade,robber_hand=p.robber,
        road_race=p.road_award,army_race=p.army)

class EconomyRouterBot(WinningOfferBot):
    def __init__(self,*args,offer,router):
        super().__init__(*args,offer=offer)
        self.variants,self.role_map,self.stop_at=router
        self.start_role=None
        self.expert="base"
        self.fixed=None
        self.original=self.policy,self.weights
        self.reverted=False

    def choose(self,v):
        if not v.phase.startswith("setup"):
            if self.start_role is None:
                self.start_role=profile(v)
                self.expert=self.role_map[self.start_role]
                if self.expert!="base":
                    p=self.variants[self.expert]
                    self.fixed=(p,adjusted(self.weights,p))
            if not self.reverted and max(v.scores)>=self.stop_at:
                self.reverted=True
            if self.fixed and not self.reverted:
                self.policy,self.weights=self.fixed
        try:
            return super().choose(v)
        finally:
            self.policy,self.weights=self.original

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return EconomyRouterBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),router=configure(cfg["economy_router"]))
