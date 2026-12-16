"""Value building sites by payouts under scarce shared-bank scenarios."""
from functools import lru_cache
from math import isfinite
from board import TILES, TOUCHES
from simulator import COSTS
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-shared-payout-capacity-v1"

def settings(cfg):
    if type(cfg) is not dict or set(cfg)!={"rival_externality","weight"} or type(cfg["rival_externality"]) is not bool:
        raise ValueError("Invalid shared payout settings")
    w=cfg["weight"]
    if type(w) not in (int,float) or not isfinite(w) or not 0<=w<=12:
        raise ValueError("Invalid shared payout weight")
    return cfg["rival_externality"],w

@lru_cache(maxsize=10000)
def table(board,buildings,blocked):
    # Joint claims by (resource, dice total), with all co-paying hexes summed.
    rows=[[[0]*4 for _ in range(13)] for _ in range(5)]
    for t,vertices in enumerate(TILES):
        total=board.numbers[t]
        if t==blocked or not total or total==7:continue
        claims=rows[board.resources[t]][total]
        for x in vertices:
            if buildings[x]:
                s,n=buildings[x];claims[s]+=n
    return tuple(tuple(tuple(row) for row in r) for r in rows)

def pays(stock,claim):
    if sum(claim)<=stock:return claim
    if sum(c>0 for c in claim)==1:return tuple(min(c,stock) for c in claim)
    return (0,0,0,0)

def stock_scenarios(v,k,r):
    # For main actions the recipe returns to the bank before the next roll.
    now=min(19,v.bank[r]+COSTS[k][r]) if v.phase=="main" else v.bank[r]
    if v.phase=="setup_settlement":
        return ((3,.25),(5,.40),(7,.35))
    # Blend immediate scarcity with replenishment/depletion stress around it.
    return ((max(1,now-4),.22),(max(1,now-2),.23),(now,.55))

def adjustment(v,a,external):
    s=v.seat
    claims=table(v.board,v.buildings,v.robber)
    increments={}
    for t in TOUCHES[a.args[0]]:
        n,r=v.board.numbers[t],v.board.resources[t]
        if not n or n==7 or t==v.robber:continue
        increments[(r,n)]=increments.get((r,n),0)+1
    own=opp=0.
    for (r,n),q in increments.items():
        old=claims[r][n]
        new=old[:s]+(old[s]+q,)+old[s+1:]
        w=(6-abs(7-n))/36
        for stock,mix in stock_scenarios(v,a.kind,r):
            if sum(new)<=stock:continue
            x,y=pays(stock,old),pays(stock,new)
            own+=w*mix*(y[s]-x[s]-q)
            if external:
                # Compare against visible opponents, never private holdings.
                opp+=w*mix*sum((x[i]-y[i])*(.18+.07*min(8,v.scores[i])) for i in range(4) if i!=s)
    return own+opp

class SharedPayoutCapacityBot(WinningOfferBot):
    def __init__(self,*args,offer,shared_payout):
        super().__init__(*args,offer=offer)
        self.shared_payout=shared_payout
        self.evaluations=0
        self.edits=0

    def score(self,v,a,road_lengths=None):
        base=super().score(v,a,road_lengths)
        external,strength=self.shared_payout
        if (not strength or a.kind not in ("settlement","city") or
                v.phase not in ("setup_settlement","main") or v.offer is not None or
                base>=100 or max(v.scores)>=9):
            return base
        delta=adjustment(v,a,external)
        self.evaluations+=1
        # Count candidate scores changed, not actual decision edits.
        self.edits+=abs(delta)>1e-12
        return base+max(-3.,min(3.,strength*delta))

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return SharedPayoutCapacityBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),shared_payout=settings(c["shared_payout"]))
