"""Recombine frozen paid-build, return-placement and discard specialists."""
from planning_piece_liquidity import PieceLiquidityBot, settings as liquidity
from planning_opening_flex import OpeningFlexBot, settings as opening
from planning_discard_route import DiscardRouteBot, settings as discard
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-phase-recombine-v1"
HEADS=("piece_liquidity","opening_flex","discard_route")

def settings(c):
    if type(c) is not dict or set(c)!={*HEADS,"which"}:
        raise ValueError("Invalid combination")
    s=c["which"]
    if not isinstance(s,str) or len(s)!=3 or any(x not in "01" for x in s):
        raise ValueError("Invalid phase mask")
    result=[]
    for head,read,m in zip(HEADS,(liquidity,opening,discard),s):
        flag,wt=read(c[head])
        result.append((flag,wt if m=="1" else 0.))
    return tuple(result)

class PhaseRecombineBot(PieceLiquidityBot,OpeningFlexBot,DiscardRouteBot):
    """Parent choose methods share the same incumbent and have disjoint phases."""
    def __init__(self,*args,offer,phase_recombine):
        WinningOfferBot.__init__(self,*args,offer=offer)
        self.piece_liquidity,self.opening_flex,self.discard_route=phase_recombine
        self.evaluations=0
        self.edits=0

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return PhaseRecombineBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),phase_recombine=settings(c["phase_recombine"]))
