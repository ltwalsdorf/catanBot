"""Price public bank-stock effects of legal maritime exchange terms."""
from functools import lru_cache
from math import isfinite

from planning_payout_race import payouts,WEIGHT
from planning_winning_offer import (WinningOfferBot, policy as previous, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS,bank_rate,covers
from weighted_bot import position_build_objectives

ARCH="planning-bank-externality-v1"


def settings(cfg):
    rel,w=cfg["relative"],cfg["weight"]
    if type(rel) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid bank externality settings")
    return rel,w


@lru_cache(maxsize=4096)
def expected(board,buildings,bank,robber):
    rows=payouts(board,buildings,bank,robber)
    return tuple(tuple(sum(w*row[s][j] for w,row in zip(WEIGHT,rows)) for j in range(5))
                 for s in range(4))


def trade(hand,stock,pay,take,rate):
    if pay==take or hand[pay]<rate or not stock[take]:
        raise ValueError("Unfunded maritime trade")
    shift=tuple(rate*(r==pay)-(r==take) for r in range(5))
    return tuple(x-y for x,y in zip(hand,shift)),tuple(x+y for x,y in zip(stock,shift))


def utility(new,old,seat,hand,scores,relative):
    own=sum((a-b)*(.7+.3/(1+n)) for a,b,n in zip(new[seat],old[seat],hand))
    if not relative:return own
    # Equal four-seat averaging would underprice enabling the visible leader.
    # Count the strongest marginal rival effect rather than adding three copies.
    bias=[(.45+.55*(scores[q]/9)**2)*sum(a-b for a,b in zip(new[q],old[q]))
          for q in range(4) if q!=seat]
    ext=.75*max(0.,max(bias))-.75*max(0.,-min(bias))
    return own-ext


class BankExternalityBot(WinningOfferBot):
    def __init__(self,*args,offer,bank_externality):
        super().__init__(*args,offer=offer)
        self.bank_externality=bank_externality
        self.bank_info=None

    def choose(self,v):
        self.bank_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        relative,w=self.bank_externality
        p=v.seat
        if (not w or locked or self.last_certificate or self.last_winning_quote or
            a.kind!="bank" or v.phase!="main" or v.offer is not None or
            v.scores[p]>=8 or max(v.scores)>=9 or min(v.bank)>7):
            return a
        options=tuple(x for x in v.actions if x.kind=="bank")
        if len(options)<2:return a
        rates=tuple(bank_rate(v.board.ports,v.buildings,p,j) for j in range(5))
        projects=tuple(COSTS[k] for k,u in position_build_objectives(v.buildings,v.roads,p)
               if (k!="settlement" or u>=4) and (k!="buy" or v.development_remaining))
        def after(x):
            pay,take=x.args
            return trade(v.hand,v.bank,pay,take,rates[pay])
        current,stock=after(a)
        funded=tuple(c for c in projects if covers(current,c))
        ref=self.score(v,a)
        if ref>=100:return a
        baseline=expected(v.board,v.buildings,stock,v.robber)
        best,d=a,.025
        for x in options:
            if x==a:continue
            hand,bank=after(x)
            if any(not covers(hand,c) for c in funded):continue
            base=self.score(v,x)
            if base<ref-2.5 or base>=100:continue
            rows=expected(v.board,v.buildings,bank,v.robber)
            # All arms use the frozen anchor hand for marginal resource weights.
            delta=utility(rows,baseline,p,current,v.scores,relative)
            z=base-ref+w*delta
            if delta>0 and z>d:
                best,d=x,z
        self.bank_info=(a,best)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return BankExternalityBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        bank_externality=settings(model["bank_externality"]))
