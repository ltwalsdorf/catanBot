"""Price the value of keeping settlement pieces usable as the road network expands."""
from functools import lru_cache
from math import isfinite
from board import EDGES,INCIDENT,settlement_site_open
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS
from weighted_bot import build_deficit

ARCH="planning-piece-liquidity-v1"
KINDS=("road","city","settlement")

def settings(c):
    if type(c) is not dict or set(c)!={"linked","weight"} or type(c["linked"]) is not bool:
        raise ValueError("Invalid stock model")
    w=c["weight"]
    if type(w) not in (float,int) or not isfinite(w) or not 0<=w<=4:
        raise ValueError("Invalid stock weight")
    return c["linked"],w

@lru_cache(maxsize=16000)
def raw_frontier(b,r,seat):
    """Count unique direct and one-edge sites, independently of settlement stock."""
    roots=set()
    for e,owner in enumerate(r):
        if owner==seat:
            roots.update(i for i in EDGES[e] if not b[i] or b[i][0]==seat)
    roots.update(i for i,h in enumerate(b) if h and h[0]==seat)
    direct={i for i in roots if settlement_site_open(b,i)}
    near=set()
    if r.count(seat)<15:
        for i in roots:
            for e in INCIDENT[i]:
                if r[e] is None:
                    x,y=EDGES[e]
                    j=y if i==x else x
                    if j not in direct and settlement_site_open(b,j):near.add(j)
    return len(direct),len(near)

def value(b,r,s,linked):
    free=5-b.count((s,1))
    if not linked:return .70*min(2,free)+.16*max(0,free-2)
    direct,near=raw_frontier(b,r,s)
    first=min(free,direct)
    later=min(max(0,free-first),near)
    # Nearby candidates can conflict, so cap both contributions. This is a
    # stock-and-connectivity potential, not a simultaneous legal full plan.
    return .78*min(first,2)+.34*min(later,2)+.08*min(free,2)

def transition(b,r,s,a):
    if a.kind=="road":
        e=a.args[0]
        return b,r[:e]+(s,)+r[e+1:]
    i=a.args[0]
    return b[:i]+((s,2 if a.kind=="city" else 1),)+b[i+1:],r

class PieceLiquidityBot(WinningOfferBot):
    def __init__(self,*args,offer,piece_liquidity):
        super().__init__(*args,offer=offer)
        self.piece_liquidity=piece_liquidity
        self.evaluations=0
        self.edits=0
    def choose(self,v):
        prepared=bool(self.cert_queue)
        a=super().choose(v)
        linked,w=self.piece_liquidity
        if (not w or prepared or self.last_certificate or self.last_winning_quote or
                v.phase!="main" or v.offer is not None or a.kind not in KINDS or
                a not in v.actions or v.scores[v.seat]>=8 or max(v.scores)>=9):
            return a
        s=v.seat
        # Don't postpone a point to put a road down: only rerank point builds
        # against other points; if a road was chosen, compare legal paid roads.
        domain=("road",) if a.kind=="road" else ("city","settlement")
        before=value(v.buildings,v.roads,s,linked)
        orig=self.score(v,a)
        stock=v.buildings.count((s,1))
        scale=(.55+.14*stock)
        rows=[]
        for move in v.actions:
            if move.kind not in domain:continue
            base=self.score(v,move)
            if base<orig-2.0 or base>=100:continue
            b,r=transition(v.buildings,v.roads,s,move)
            delta=value(b,r,s,linked)-before
            rem=tuple(h-c for h,c in zip(v.hand,COSTS[move.kind]))
            afford=1-.075*min(4,build_deficit(rem,COSTS["settlement"]))
            rows.append((base+w*scale*afford*delta,move))
        here=next((x for x,m in rows if m==a),None)
        if here is None or len(rows)<2:return a
        self.evaluations+=1
        best,m=max(rows,key=lambda t:(t[0],t[1].kind,tuple(-i for i in t[1].args)))
        if best>here+.045:
            self.edits+=1
            return m
        return a

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return PieceLiquidityBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),piece_liquidity=settings(c["piece_liquidity"]))
