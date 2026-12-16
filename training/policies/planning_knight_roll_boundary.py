"""Compare pre-roll Knight timing with the rule that the stolen card counts on a seven."""
from dataclasses import replace
from math import isfinite

from board import TILES
from planning_payout_race import payouts,WEIGHT
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS,Game
from weighted_bot import position_build_objectives

ARCH="planning-knight-roll-boundary-v1"
ROLL=Action("roll")
KNIGHT=Action("knight")


def settings(cfg):
    exact,w=cfg["exact"],cfg["weight"]
    if type(exact) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=32:
        raise ValueError("Invalid Knight roll-boundary profile")
    return exact,w


def project(h,goals,discard=False):
    total=sum(h)
    keep=total-total//2 if discard and total>7 else total
    return max((w/(1+sum(c)-min(keep,sum(min(x,y) for x,y in zip(h,c))))**2
                for c,w in goals),default=0.)+.055*keep


def plus(h,k):
    return h if k is None else h[:k]+(h[k]+1,)+h[k+1:]


def delta(h,old,new,loot,goals,exact):
    """Expected own readiness differential during the immediate roll only."""
    value=0.
    for i,weight in enumerate(WEIGHT):
        if i==5:
            # With no Knight the roller can still place the robber after a
            # natural seven; its post-discard steal isn't counted on either side.
            rhs=h
            lhs=sum(p*project(plus(h,k) if exact else h,goals,True) for k,p in loot)
            value+=weight*(lhs-project(rhs,goals,True))
        else:
            before=tuple(x+y for x,y in zip(h,old[i]))
            after=tuple(x+y for x,y in zip(h,new[i]))
            lhs=sum(p*project(plus(after,k),goals) for k,p in loot)
            value+=weight*(lhs-project(before,goals))
    return value


def robber_options(v):
    out=[]
    for tile,vs in enumerate(TILES):
        if tile==v.robber:continue
        victims=sorted({v.buildings[x][0] for x in vs
                       if v.buildings[x] and v.buildings[x][0]!=v.seat and v.hand_sizes[v.buildings[x][0]]})
        out.extend(Action("robber",(tile,q)) for q in victims or (None,))
    return tuple(out)


class KnightRollBoundaryBot(WinningOfferBot):
    def __init__(self,*args,offer,knight_roll_boundary):
        super().__init__(*args,offer=offer)
        self.knight_roll_boundary=knight_roll_boundary
        self.roll_boundary_info=None

    def choose(self,v):
        self.roll_boundary_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        exact,w=self.knight_roll_boundary
        p=v.seat
        if (not w or locked or self.last_certificate or self.last_winning_quote or
            a!=KNIGHT or v.phase!="roll" or ROLL not in v.actions or
            v.scores[p]>=8 or len(v.hand)!=5 or not 5<=sum(v.hand)<=12):
            return a
        army=list(v.knights_played);army[p]+=1
        if v.army_award!=p and Game.award(army,3,v.army_award)==p:return a
        current=replace(v,phase="robber",knights_played=tuple(army),actions=robber_options(v))
        target=max(current.actions,key=lambda x:self.score(current,x))
        tile,q=target.args
        if q is None:return a
        counts=self._expected(q)
        n=sum(counts)
        loot=tuple((j,x/n) for j,x in enumerate(counts) if x>0) if n>0 else tuple((j,.2) for j in range(5))
        old=tuple(r[p] for r in payouts(v.board,v.buildings,v.bank,v.robber))
        new=tuple(r[p] for r in payouts(v.board,v.buildings,v.bank,tile))
        weights={"city":1.,"settlement":.95,"buy":.48}
        goals=tuple((COSTS[k],weights[k]) for k,z in position_build_objectives(v.buildings,v.roads,p)
                    if k in weights and (k!="settlement" or z>=4) and (k!="buy" or v.development_remaining))
        if not goals:return a
        near=delta(v.hand,old,new,loot,goals,exact)
        headroom=max(0.,self.score(v,a)-self.score(v,ROLL))
        b=ROLL if near<0 and -w*near>headroom+.025 else a
        self.roll_boundary_info=(a,b,sum(v.hand),near,headroom)
        return b


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return KnightRollBoundaryBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        knight_roll_boundary=settings(model["knight_roll_boundary"]))
