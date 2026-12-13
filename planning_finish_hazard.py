"""Fit finish-by-next-visit hazards from public, competing-player outcomes."""
from dataclasses import replace
from functools import lru_cache
from math import exp,isfinite
from board import TILES
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_counteroffer import possible_builds,change_in_finish
from planning_trade_defense import active_seat,payer_bundles
from resource_tracker import change
from simulator import Action,COSTS,Game,bank_rate,covers,longest_road

ARCH="planning-finish-hazard-v1"
FEATURES=("bias","public_points","nine_points","relative_turn","main_phase","cards",
          "development_cards","total_production","dev_production_floor","city_production_floor",
          "best_bank_rate","near_army","near_road_award","deck_remaining","front_running")
N=len(FEATURES)

@lru_cache(maxsize=2048)
def road_lengths(buildings,roads):
    return tuple(longest_road(buildings,roads,p) for p in range(4))

def first_visit(active,target,turn):
    return turn+(target-active)%4

def vector(v,target):
    score=v.scores[target]
    inc=production(v.board,v.buildings,v.robber)[target]
    active=active_seat(v)
    rs=road_lengths(v.buildings,v.roads)
    needed=max(5,max(rs[p] for p in range(4) if p!=target)+(v.road_award is not None))
    road=(v.road_award!=target)*max(0,3-max(0,needed-rs[target]))/3
    counts=list(v.knights_played);counts[target]+=1
    army=v.army_award!=target and Game.award(counts,3,v.army_award)==target
    rate=min(bank_rate(v.board.ports,v.buildings,target,r) for r in range(5))
    return (1.,score/10,float(score>=9),((target-active)%4)/3,float(target==active and v.phase=="main"),
            min(1.5,v.hand_sizes[target]/10),min(1.5,v.development_sizes[target]/4),
            min(1.8,sum(inc)),min(1.,4*min(inc[2],inc[3],inc[4])),
            min(1.,4*min(inc[3],inc[4])),(4-rate)/2,
            float(army)*min(1.,v.development_sizes[target]),road,v.development_remaining/25,
            float(score>=max(s for p,s in enumerate(v.scores) if p!=target)))

def probabilities(weights,features):
    p,q=tuple(1/(1+exp(-max(-24.,min(24.,sum(a*b for a,b in zip(w,features)))))) for w in weights)
    return p,max(p,q)

def clock(weights,v,target):
    return probabilities(weights,vector(v,target))

def configure(c):
    if not isinstance(c,dict) or set(c)!={"weights","robber","trade","horizon"}:
        raise ValueError("Invalid finish hazard checkpoint")
    w=c["weights"];r,t,h=c["robber"],c["trade"],c["horizon"]
    if (not isinstance(w,list) or len(w)!=2 or
        any(not isinstance(row,list) or len(row)!=N or any(type(x) not in (int,float)
              or not isfinite(x) or abs(x)>60 for x in row) for row in w)):
        raise ValueError("Invalid hazard coefficients")
    if any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=hi
           for x,hi in ((r,10),(t,6),(h,1))):
        raise ValueError("Invalid hazard intervention settings")
    return tuple(map(tuple,w)),float(r),float(t),float(h)

class FinishHazardBot(WinningOfferBot):
    def __init__(self,*args,offer,hazard):
        super().__init__(*args,offer=offer)
        self.hazard_weights,self.robber_hazard,self.trade_hazard,self.horizon=hazard
        self.last_hazard=()

    def forecast(self,v,p):
        first,two=clock(self.hazard_weights,v,p)
        return (1-self.horizon)*first+self.horizon*two

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.last_hazard=()
        if queued or self.last_certificate or self.last_winning_quote:return a
        if a.kind=="robber" and self.robber_hazard and v.scores[v.seat]<9:
            rivals=[p for p in range(4) if p!=v.seat]
            if max(v.scores[p] for p in rivals)<6:return a
            risks={p:self.forecast(v,p) for p in rivals}
            mean=sum(risks.values())/len(risks)
            shifts={p:risks[p]-mean for p in rivals}
            def value(action):
                tile,victim=action.args
                pips=6-abs(7-v.board.numbers[tile]) if v.board.numbers[tile] else 0
                loss=sum(shifts.get(s,0.)*level for i in TILES[tile] if (b:=v.buildings[i]) for s,level in [b])
                return self.score(v,action)+self.robber_hazard*(loss*pips/5+.26*shifts.get(victim,0.))
            selected=max((x for x in v.actions if x.kind=="robber"),key=value)
            uplift=value(selected)-value(a)
            if selected!=a and uplift>.12:
                self.last_hazard=(a,selected,"robber",uplift)
                return selected
        if a.kind in ("accept","confirm") and self.trade_hazard and v.offer is not None:
            rival,give,take=payer_bundles(v.offer,v.seat)
            if v.scores[rival]<7 or not covers(v.hand,give):return a
            before=self.forecast(v,rival)
            if before<.10:return a
            decline=Action("reject" if a.kind=="accept" else "cancel")
            if decline not in v.actions:return a
            own_finish=change_in_finish(v.hand,change(v.hand,give,take),possible_builds(v,v.seat))
            if own_finish and v.scores[v.seat]>=8:return a
            # Same feasible posterior before and after; infer only from legal public actions.
            goals=possible_builds(v,rival)
            if not goals:return a
            hands=[(h,m) for h,m in self.beliefs(rival).items() if covers(h,take)]
            total=sum(m for _,m in hands)
            if total<=0:return a
            jump=sum(m*change_in_finish(h,change(h,take,give),goals) for h,m in hands)/total
            if jump<=0:return a
            surplus=max(0.,self.own_value(v,rival,give,take))
            toll=self.trade_hazard*before*jump*(1. if rival==active_seat(v) else .55)
            if toll>surplus+.23+.5*float(own_finish):
                self.last_hazard=(a,decline,"trade",toll-surplus)
                return decline
        return a

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return FinishHazardBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),hazard=configure(cfg["finish_hazard"]))
