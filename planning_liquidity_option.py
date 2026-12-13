"""Price cards by the public near-term production lottery over actual legal projects."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS
from weighted_bot import build_objectives, build_deficit, hand_progress

ARCH = "planning-liquidity-option-v1"
ZERO = (0,)*5
PIPS = (1,2,3,4,5,6,5,4,3,2,1)


def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"horizon","blend","bottleneck"}:
        raise ValueError("Invalid liquidity option parameters")
    n,b,h=(cfg[k] for k in ("horizon","blend","bottleneck"))
    if (type(n) is not int or n not in (1,2) or
            any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=1 for x in (b,h))):
        raise ValueError("Invalid liquidity option bounds")
    return n,b,h


@lru_cache(maxsize=4096)
def production_claims(board, buildings, blocked, seat):
    """Roll-indexed own and other claims, combining multiple tiles on each pip."""
    mine = [[[0]*5 for _ in (0,1)] for _ in range(11)]
    count_rivals = [[0]*5 for _ in range(11)]
    for t, corners in enumerate(TILES):
        r,n=board.resources[t],board.numbers[t]
        if t==blocked or not n or r is None:
            continue
        others=set()
        for i in corners:
            if buildings[i]:
                p,level=buildings[i]
                mine[n-2][int(p!=seat)][r]+=level
                if p!=seat:others.add((r,p))
        for r,p in others:
            count_rivals[n-2][r]|=1<<p
    return tuple((tuple(a),tuple(b),tuple(mask.bit_count() for mask in c))
                 for (a,b),c in zip(mine,count_rivals))


def pay(claim, bank):
    own,others,other_seats=claim
    mine=[]; paid=[]
    for a,b,k,n in zip(own,others,other_seats,bank):
        if a+b<=n:
            mine.append(a); paid.append(a+b)
        elif k+bool(a)==1:
            mine.append(min(a,n)); paid.append(n)
        else:
            mine.append(0); paid.append(0)
    return tuple(mine), tuple(n-x for n,x in zip(bank,paid))


@lru_cache(maxsize=8192)
def lottery(table,bank,horizon):
    """Exact fixed-board payout lottery. No roll-7 redistribution, builds, ports, or restocks."""
    result=Counter()
    for claim,w in zip(table,PIPS):
        receipt,stock=pay(claim,bank)
        if horizon==1:
            result[receipt]+=w
        else:
            for next_claim,z in zip(table,PIPS):
                next_receipt,_=pay(next_claim,stock)
                result[tuple(a+b for a,b in zip(receipt,next_receipt))]+=w*z
    assert sum(result.values())==36**horizon
    return tuple(sorted(result.items()))


@lru_cache(maxsize=65536)
def option_value(hand, goals, distribution, horizon, bottleneck):
    project = 0.
    # Averages after an unknown roll, taking the best *feasible in each state*
    # rather than building from fractional average cards. Keep the accumulation
    # and current net card incentive on the actual hand only.
    for receipt,frequency in distribution:
        h=tuple(x+y for x,y in zip(hand,receipt))
        best=max((w/(1+build_deficit(h,COSTS[k]))**2 for k,w in goals),default=0.)
        readiness=max((w for k,w in goals if k in ("city","settlement")
                       and build_deficit(h,COSTS[k])==0),default=0.)
        project+=frequency*((1.-bottleneck)*best+bottleneck*readiness)
    return project/(36**horizon)+.12*sum(min(n,3) for n in hand)


class LiquidityBot(WinningOfferBot):
    def __init__(self,*args,offer,liquidity):
        super().__init__(*args,offer=offer)
        self.liquidity=liquidity
        self.liquidity_calls=0
        self.liquidity_nonzero=0
        self.shadow_off=False

    def build_progress(self,v,hand):
        old=super().build_progress(v,hand)
        n,blend,focus=self.liquidity
        if (self.shadow_off or not blend or v.phase!="main" or v.scores[v.seat]>=8
                or max(v.scores)>=9 or getattr(self,"last_certificate",()) or self.cert_queue):
            return old
        if not any(v.bank):
            return old
        table=production_claims(v.board,v.buildings,v.robber,v.seat)
        dist=lottery(table,v.bank,n)
        if len(dist)==1 and dist[0][0]==ZERO:
            return old
        goals=tuple((k,w) for k,w in build_objectives(v)
                    if (k!="buy" or v.development_remaining) and (k!="settlement" or w>=4))
        if not goals:
            return old
        current=option_value(hand,goals,dist,n,focus)
        self.liquidity_calls+=1
        self.liquidity_nonzero+=abs(current-old)>1e-9
        return old+blend*(current-old)


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return LiquidityBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),liquidity=configure(cfg["liquidity_option"]))
