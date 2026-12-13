"""Use visible funded finishing routes to choose a robber victim."""
from dataclasses import replace
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_cards import read_cards
from planning_certified_finish import State,advance,score,steps
from planning_counteroffer import read_counter
from planning_extended_finish import ExtendedFinishBot,policy as older,read_ext
from planning_monopoly import read_monopoly
from planning_robber_pressure import context as robber_context,features as robber_features
from planning_snake import read_snake
from planning_trade_defense import read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from resource_tracker import change
from simulator import bundle,available_road_sites,longest_road

FEATURES=("original_tile_score","has_victim","own_card_point","own_card_dev","own_tile_cost",
          "rival_block","current_route_seen","current_route_denied","route_denial_near",
          "route_denial_relative_leader","early_order","rival_exposure","visible_pressure",
          "production_pressure","next_player_tile_block","non_rival_tile_denial","target_at_eight")


@lru_cache(maxsize=8192)
def funded(board,state,seat,depth):
    """True/False for bounded search; None if the node cap prevents a conclusion."""
    possible=[state]
    seen={state}
    visited=0
    for h in range(1,depth+1):
        future=[]
        for node in possible:
            if score(node,seat)+(depth-h+1)+(2 if node.road_holder!=seat else 0)<10:
                continue
            for a in steps(node,seat,board,bank=h<depth):
                visited+=1
                if visited>135:return None
                child=advance(node,seat,board,a)
                if score(child,seat)>=10:return True
                if child not in seen and h<depth:
                    seen.add(child);future.append(child)
        if not future:break
        possible=future
    return False


def near_candidate(v,s):
    p=v.scores[s]
    if p>=9:return True
    # Visible road prize or cut could add two VP; it is not just a nine-point race.
    return p>=7 and v.road_award!=s and v.roads.count(s)>=5 and longest_road(v.buildings,v.roads,s)>=4


def loss_value(board,st,s,depth=3):
    n=sum(st.hand)
    if not n or funded(board,st,s,depth) is not True:
        return False,0.
    removed=sum(c for r,c in enumerate(st.hand) if c and funded(
        board,replace(st,hand=change(st.hand,give=bundle([r]))),s,depth) is False)
    return True,removed/n


def estimate(bot,v,s,depth=3):
    if s is None or not near_candidate(v,s):
        return 0.,0.
    beliefs=bot.beliefs(s)
    if not beliefs:
        return 0.,0.
    total=sum(beliefs.values())
    if not total:
        return 0.,0.
    mass=denied=0.
    points=v.scores[s]-2*(s==v.road_award)
    for h,p in sorted(beliefs.items(),key=lambda t:-t[1])[:8]:
        st=State(v.buildings,v.roads,h,v.bank,points,v.road_award)
        ready,cut=loss_value(v.board,st,s,depth)
        mass+=p*ready
        denied+=p*cut
    # Omitted states are never counted as funded or denied.
    return mass/total,denied/total


def row(bot,v,a,ctx,risks):
    tile,s=a.args
    z=robber_features(bot,v,a,ctx)
    own=v.seat
    current,removed=risks.get(s,(0.,0.))
    gap=(s-own)%4 if s is not None else 0
    pos=0. if s is None else v.scores[s]/10
    adjacent=tuple(v.buildings[i] for i in TILES[tile] if v.buildings[i])
    roll=v.board.numbers[tile]
    pips=(6-abs(7-roll))/6 if roll else 0.
    rival_power=sum(q*pips for actor,q in adjacent if actor!=own)/3.
    next_power=sum(q*pips for actor,q in adjacent if actor==(own+1)%4)
    weak=sum(q*pips for actor,q in adjacent if actor!=own and v.scores[actor]<7)/3.
    return (z[0],z[1],z[7],z[8],z[9],z[10],current,removed,
            removed*(1. if gap==1 else .65 if gap==2 else .42),
            removed*pos,float(gap==1),rival_power,pos,z[13],next_power,weak,
            float(s is not None and v.scores[s]==8))


def options(bot,v,base):
    if v.phase!="robber" or base.kind!="robber" or len(v.actions)<2:
        return []
    seats=sorted({a.args[1] for a in v.actions if a.kind=="robber" and a.args[1] is not None})
    if not any(near_candidate(v,p) for p in seats):
        return []
    risks={p:estimate(bot,v,p) for p in seats}
    if max((d for _,d in risks.values()),default=0.)<.035:
        return []
    ctx=robber_context(bot,v)
    x0=row(bot,v,base,ctx,risks)
    out=[]
    for a in v.actions:
        if a.kind!="robber" or a==base:
            continue
        x=row(bot,v,a,ctx,risks)
        # Do not give up a viable steal unless the alternate materially improves target value.
        if x[1]<x0[1] or x[4]>x0[4]+.85:
            continue
        d=tuple(t-s for t,s in zip(x,x0))
        if abs(d[7])>=.025 or (x[7]>=.035 and abs(d[14])>.17):
            out.append((a,d,d[8]+.15*d[0]+.12*d[14]))
    return out


def read_denial(c):
    if not isinstance(c,dict) or set(c)!={"weights","floor","overlay"}:
        raise ValueError("Invalid route denial config")
    w,f,o=c["weights"],c["floor"],c["overlay"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w)
        or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid route denial weights or floor")
    return tuple(w),f,read_ext(o)


class RouteDenialBot(ExtendedFinishBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,denial):
        w,f,o=denial
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense,o)
        self.denial_weights,self.denial_floor=w,f

    def choose(self,v):
        base=super().choose(v)
        ranks=((sum(x*y for x,y in zip(self.denial_weights,d)),hint,a) for a,d,hint in options(self,v,base))
        best=max(ranks,key=lambda r:r[:2],default=None)
        return best[2] if best and best[0]>self.denial_floor else base


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-route-denial-v1":
        return older(seed,seat,cfg)
    return RouteDenialBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                          read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                          read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                          read_defense(cfg["trade_defense"]),read_denial(cfg["route_denial"]))
