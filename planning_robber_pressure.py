"""Rerank legal robber targets by marginal build denial, not just public score."""
from math import isfinite
from board import TILES
from planning_cards import read_cards
from planning_counteroffer import possible_builds,read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from resource_tracker import change
from simulator import COSTS,bundle,covers
from weighted_bot import build_deficit

FEATURES=("base","stolen_card","victim_vp","not_yet_affordable","last_build_denial",
          "last_build_race","next_turn_denial","own_new_build_affordability",
          "own_deck_affordability","own_production_cost","late_leader_block",
          "overall_rival_block","port_engine","tight_resource_block","weak_rival_block")


def has_build(hand,goals):
    return any(covers(hand,cost) for cost in goals)


def deny_last_build(hand,goals):
    """Probability a uniformly selected physical card removes every point build."""
    n=sum(hand)
    if not n or not has_build(hand,goals):
        return 0.
    return sum(held for r,held in enumerate(hand) if held and
               not has_build(change(hand,give=bundle([r])),goals))/n


def victim_stats(bot,view,victim):
    own=view.seat
    home=tuple(COSTS[k] for k in possible_builds(view,own))
    ready=has_build(view.hand,home)
    can_buy=bool(view.development_remaining and not covers(view.hand,COSTS["buy"]))
    own_point=tuple(float(not ready and has_build(change(view.hand,take=bundle([r])),home)) for r in range(5))
    own_buy=tuple(float(can_buy and covers(change(view.hand,take=bundle([r])),COSTS["buy"])) for r in range(5))
    goals=tuple(COSTS[k] for k in possible_builds(view,victim))
    mass=denial=unready=ours=development=0.
    shortage=[0.]*5
    for hand,p in bot.beliefs(victim).items():
        n=sum(hand)
        if not n:
            continue
        mass+=p
        denial+=p*deny_last_build(hand,goals)
        not_ready=not has_build(hand,goals)
        unready+=p*not_ready
        ours+=p*sum(cards*own_point[r] for r,cards in enumerate(hand))/n
        development+=p*sum(cards*own_buy[r] for r,cards in enumerate(hand))/n
        if not_ready and goals:
            # Value depriving production when a single resource closes the gap.
            for cost in goals:
                if build_deficit(hand,cost)==1:
                    for r in range(5):
                        if cost[r]>hand[r]:
                            shortage[r]+=p
                            break
    if not mass:
        return (0.,0.,0.,0.,(0.,)*5)
    return (denial/mass,unready/mass,ours/mass,development/mass,tuple(min(1.,s/mass) for s in shortage))


def context(bot,view):
    seats={a.args[1] for a in view.actions if a.kind=="robber" and a.args[1] is not None}
    return {s:victim_stats(bot,view,s) for s in seats},production(view.board,view.buildings,view.robber)


def features(bot,view,a,ctx):
    tbl,rates=ctx
    t,victim=a.args
    own=view.seat
    card=view.board.resources[t]
    n=view.board.numbers[t]
    p=(6-abs(7-n))/6 if n else 0.
    exposure=[0.]*4
    for v in TILES[t]:
        b=view.buildings[v]
        if b is not None:
            exposure[b[0]]+=p*b[1]
    leader=max(view.scores[i] for i in range(4) if i!=own)
    blocked=0.
    overall=sum(exposure[i] for i in range(4) if i!=own)/3
    weak=sum(exposure[i] for i in range(4) if i!=own and view.scores[i]+3<=leader)/3
    near=sum(exposure[i]*(max(0,min(1,(view.scores[i]-4)/5))) for i in range(4) if i!=own)/3
    port=0.
    if card is not None:
        for i,stats in tbl.items():
            blocked+=exposure[i]*stats[4][card]*(view.scores[i]/9)
            port+=exposure[i]*max(0.,rates[i][card]-.4)
    own_block=exposure[own]/2
    base=max(-18.,min(18.,bot.score(view,a)))/12
    if victim is None:
        return (base,0.,0.,0.,0.,0.,0.,0.,0.,own_block,near,overall,port,blocked/3,weak)
    denial,unready,ours,dev,_=tbl[victim]
    vp=view.scores[victim]
    pressure=max(0.,min(1.,(vp-5)/4))
    distance=(victim-own)%4
    return (base,1.,vp/9,unready,denial,denial*pressure,denial*pressure*(1. if distance==1 else .35),
            ours,dev,own_block,near,overall,port,blocked/3,weak)


def proposals(bot,view,original):
    if view.phase!="robber" or original.kind!="robber" or len(view.actions)<2:
        return []
    ctx=context(bot,view)
    x0=features(bot,view,original,ctx)
    rows=[]
    for a in view.actions:
        if a==original or a.kind!="robber":
            continue
        x=features(bot,view,a,ctx)
        rows.append((a,tuple(y-z for y,z in zip(x,x0)),x))
    return rows


def read_pressure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid pressure checkpoint")
    w,f=cfg["weights"],cfg["floor"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid pressure coefficients")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2:
        raise ValueError("Invalid pressure threshold")
    return tuple(w),f


class RobberPressureBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,floor):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.pressure_weights,self.pressure_floor=weights,floor

    def choose(self,view):
        original=super().choose(view)
        if view.phase!="robber" or not self.tracker:
            return original
        rows=proposals(self,view,original)
        if not rows:
            return original
        def score(row):
            _,d,x=row
            if d[0]<-.35:
                return -1.
            return sum(w*f for w,f in zip(self.pressure_weights,d))
        best=max(rows,key=score)
        return best[0] if score(best)>self.pressure_floor else original


def policy(seed,seat,config):
    if config.get("architecture")!="planning-robber-pressure-v1":
        return older(seed,seat,config)
    return RobberPressureBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                             read_cards(config["cards"]),read_counter(config["counteroffer"]),
                             read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                             read_defense(config["trade_defense"]),*read_pressure(config["robber_pressure"]))
