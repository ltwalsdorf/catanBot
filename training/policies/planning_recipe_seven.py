"""Price first-seven risk in lost project readiness rather than raw card count."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_flexible_investment import after,KINDS
from planning_certified_finish import initial
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS
from weighted_bot import position_build_objectives

ARCH="planning-recipe-seven-v1"


@lru_cache(maxsize=4096)
def payouts(board,buildings,robber,bank,seat):
    own=[[0]*5 for _ in range(13)]
    all_=[[0]*5 for _ in range(13)]
    for i,sites in enumerate(TILES):
        n,r=board.numbers[i],board.resources[i]
        if i==robber or not n or r is None:continue
        for j in sites:
            if (b:=buildings[j]) is not None:
                all_[n][r]+=b[1]
                if b[0]==seat:own[n][r]+=b[1]
    out=Counter()
    for n in range(2,13):
        if n!=7:
            out[tuple(x if all_[n][j]<=bank[j] else min(x,bank[j]) if all_[n][j]==x else 0
                  for j,x in enumerate(own[n]))]+=6-abs(7-n)
    return tuple(out.items())


def loss(hand,goals,mode):
    total=sum(hand)
    if total<=7:return 0.
    throw=total//2
    if mode=="count":return .16*throw
    keep=total-throw
    full=reserved=0.
    for cost,w in goals:
        matched=sum(min(a,b) for a,b in zip(hand,cost))
        target=sum(cost)
        full=max(full,w/(1+target-matched)**2)
        # A best discard for this single recipe can always retain that many
        # useful cards; max across recipes requires no simultaneous packing.
        reserved=max(reserved,w/(1+target-min(keep,matched))**2)
    return full-reserved+.04*throw


def risk(v,state,goals,mode):
    h=state.hand
    direct=loss(h,goals,mode)
    # First seven on the next roll, or after exactly one non-seven roll.
    # No hypothetical theft/trading; observer knows stock and board, not hands.
    return direct/6+sum(w*loss(tuple(x+y for x,y in zip(h,d)),goals,mode) for d,w in
           payouts(v.board,state.buildings,v.robber,state.bank,v.seat))/216


def options(bot,v,a,*,locked,mode):
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
            or v.offer is not None or a.kind not in KINDS or sum(v.hand)<7
            or v.scores[v.seat]>=8 or max(v.scores)>=9 or a.kind in ("city","settlement")):
        return ()
    base=bot.score(v,a)
    scores=[]
    if base>=100:return ()
    for b in v.actions:
        if b==a or b.kind not in KINDS:continue
        score=bot.score(v,b)
        if score>=100:return ()
        if score>=base-1.8:scores.append((b,score-base))
    if not scores:return ()
    roots=tuple((COSTS[k],1. if w>=4 else .55 if k=="buy" else .24)
                for k,w in position_build_objectives(v.buildings,v.roads,v.seat)
                if (k!="settlement" or w>=4) and (k!="buy" or v.development_remaining>1))
    root=initial(v)
    origin=risk(v,after(v,root,a),roots,mode)
    return tuple((b,g,origin-risk(v,after(v,root,b),roots,mode))
                 for b,g in sorted(scores,key=lambda x:(-x[1],x[0].kind,x[0].args))[:8])


def select(a,opts,*,weight):
    row=max(opts,key=lambda x:(x[1]+weight*x[2],x[0].kind,x[0].args),default=None)
    if row is None:return a,0.,0.
    q,g,d=row
    return (q if d>0 and g+weight*d>.035 else a),g,d


def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weight"}:
        raise ValueError("Invalid recipe seven settings")
    m,w=c["mode"],c["weight"]
    if m not in ("recipe","count") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid recipe seven values")
    return m,w


class RecipeSevenBot(WinningOfferBot):
    def __init__(self,*args,offer,recipe_seven):
        super().__init__(*args,offer=offer)
        self.recipe_seven=recipe_seven
        self.changed=-1
        self.seven_info=None

    def choose(self,v):
        self.seven_info=None
        locked=bool(self.cert_queue) or self.changed==v.turn
        a=super().choose(v)
        m,w=self.recipe_seven
        if not w:return a
        opts=options(self,v,a,locked=locked,mode=m)
        b,g,d=select(a,opts,weight=w)
        if opts:self.seven_info=a,b,g,d
        if a!=b:self.changed=v.turn
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return RecipeSevenBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),recipe_seven=configure(c["recipe_seven"]))
