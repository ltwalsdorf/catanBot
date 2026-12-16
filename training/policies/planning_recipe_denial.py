"""Predict the eight-turn scoring-build effect of a particular robber action."""
from math import isfinite

from board import TILES
from planning_build_horizon import features as state, sigmoid
from planning_counteroffer import possible_builds
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS

ARCH="planning-recipe-denial-v1"
SHORT=("raw","own_denied","rival_denied","predicted_builder_denied","steal",
       "victim_cards","victim_predicted_build")
LONG=SHORT+("rich_recipe_bottleneck","own_recipe_bottleneck","victim_stolen_recipe","own_stolen_recipe")


def debt(resource,goals,hand):
    if resource is None or not goals:
        return 0.
    # Weight deficits by closeness to a currently geometric scoring goal.
    w=0.
    for k in goals:
        gaps=tuple(max(0,y-x) for x,y in zip(hand,COSTS[k]))
        w=max(w,gaps[resource]/(1+sum(gaps)))
    return w


def context(bot,v,forecast):
    all_seats=range(4)
    own=v.seat
    risks={p:sigmoid(sum(x*y for x,y in zip(forecast,state(bot,v,p)))) for p in all_seats if p!=own}
    goals={p:possible_builds(v,p) for p in all_seats}
    debt_by_seat={}
    card_by_seat={}
    for p in all_seats:
        if p==own:
            hands=[(v.hand,1.)]
        else:
            hands=sorted(bot.beliefs(p).items(),key=lambda item:-item[1])[:16]
        weight=max(1.e-12,sum(w for _,w in hands))
        debt_by_seat[p]=tuple(sum(w*debt(r,goals[p],h) for h,w in hands)/weight for r in range(5))
        card_by_seat[p]=tuple(sum(w*h[r]/max(1,sum(h)) for h,w in hands)/weight for r in range(5))
    return risks,debt_by_seat,card_by_seat


def vector(v,a,absolute,ctx):
    seat=v.seat
    risk,debt_by_seat,card_by_seat=ctx
    tile,victim=a.args
    num=v.board.numbers[tile]
    pips=(6-abs(7-num))/5 if num else 0.
    resource=v.board.resources[tile]
    own=rival=pressure=targeted=own_target=0.
    for z in TILES[tile]:
        if (b:=v.buildings[z]) is None:continue
        p,n=b
        if p==seat:
            own+=n*pips
            own_target+=n*pips*(debt_by_seat[p][resource] if resource is not None else 0.)
        else:
            rival+=n*pips
            pressure+=n*pips*risk[p]
            targeted+=n*pips*risk[p]*(debt_by_seat[p][resource] if resource is not None else 0.)
    if victim is None:
        steal=hand=ready=vic=take=0.
    else:
        rates=card_by_seat[victim]
        steal=1.
        hand=min(1.4,v.hand_sizes[victim]/10.)
        ready=risk[victim]
        # Requirement of this resource is not identical to having an exact
        # funded recipe. Treat this as own need and opponent resource mix.
        vic=ready*sum(x*y for x,y in zip(rates,debt_by_seat[victim]))
        take=sum(x*y for x,y in zip(rates,debt_by_seat[seat]))
    return (absolute/4,own,rival,pressure,steal,hand,ready,targeted,own_target,vic,take)


def menu(bot,v,anchor,*,locked):
    if type(locked) is not bool:
        raise ValueError("Invalid proof lock")
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="robber"
            or anchor.kind!="robber" or max(v.scores)>=9):
        return ()
    base=bot.score(v,anchor)
    if base>=100:
        return ()
    alt=[(x,bot.score(v,x)) for x in v.actions if x.kind=="robber" and x!=anchor]
    alt=[(x,s) for x,s in alt if base-2.0<=s<100]
    if not alt:
        return ()
    return ((anchor,base),*alt)


def difference(a,b):
    return tuple(x-y for x,y in zip(a,b))


def evaluate(bot,v,rows,*,forecast,w,gain):
    if not rows:
        return None
    ctx=context(bot,v,forecast)
    a,base=rows[0]
    root=vector(v,a,base,ctx)
    best=a; rank=.035
    for b,s in rows[1:]:
        d=difference(vector(v,b,s,ctx),root)
        val=s-base+gain*sum(x*y for x,y in zip(w,d))
        if val>rank:
            best,rank=b,val
    return best


def configure(x):
    if not isinstance(x,dict) or set(x)!={"forecast","weights","gain"}:
        raise ValueError("Invalid recipe-denial configuration")
    f,w,g=x["forecast"],x["weights"],x["gain"]
    if (not isinstance(f,list) or len(f)!=17 or not isinstance(w,list) or len(w) not in (len(SHORT),len(LONG))
            or any(type(y) not in (int,float) or not isfinite(y) or abs(y)>36 for y in [*f,*w,g]) or not 0<=g<=20):
        raise ValueError("Invalid recipe-denial values")
    return tuple(f),tuple(w),g


class RecipeDenialBot(WinningOfferBot):
    def __init__(self,*args,offer,recipe_denial):
        super().__init__(*args,offer=offer)
        self.recipe_denial=recipe_denial
        self.denial_info=None

    def choose(self,v):
        self.denial_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        f,w,g=self.recipe_denial
        rows=menu(self,v,a,locked=locked) if g else ()
        if not rows:
            return a
        b=evaluate(self,v,rows,forecast=f,w=w,gain=g)
        self.denial_info=a,b
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return RecipeDenialBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),recipe_denial=configure(c["recipe_denial"]))
