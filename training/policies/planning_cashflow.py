"""Price legal economic moves by the next paying roll after each move."""
from dataclasses import replace
from functools import lru_cache

from planning_certified_finish import initial, advance, score
from planning_payout_race import payouts
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import COSTS,bank_rate
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-cashflow-v1"
KINDS=frozenset(("bank","road","settlement","city","buy","end"))
POINTS=frozenset(("settlement","city"))


def settings(cfg):
    if type(cfg)!=dict or set(cfg)!={"mode"} or cfg["mode"] not in ("matched","expected","risk"):
        raise ValueError("Invalid cashflow settings")
    return cfg["mode"]


def leaf(v,state,a):
    if a.kind=="end":
        return state
    if a.kind=="buy":
        return replace(state,hand=change(state.hand,give=COSTS["buy"]),
                       bank=change(state.bank,take=COSTS["buy"]))
    return advance(state,v.seat,v.board,a)


@lru_cache(maxsize=20000)
def payoff(hand,goals):
    return max((w/(1+build_deficit(hand,recipe))**1.5 for recipe,w in goals),default=0.)


def reserve(hand,goals):
    n=sum(hand)
    if n<=7:
        return payoff(hand,goals)
    return max((w/(1+sum(c)-min(n-n//2,sum(min(x,y) for x,y in zip(c,hand))))**1.5
                for c,w in goals),default=0.)


@lru_cache(maxsize=10000)
def prospects(board,robber,seat,st,deck,mode):
    b,r,h=st.buildings,st.roads,st.hand
    income=production(board,b,robber)[seat]
    weights={"city":1.1,"settlement":1.,"buy":.52,"road":.22}
    goals=tuple((COSTS[k],weights[k]) for k,w in position_build_objectives(b,r,seat)
                if (k!="settlement" or w>=4) and (k!="buy" or deck))
    direct=payoff(h,goals)
    if mode=="matched":
        near=direct
    else:
        new=reserve(h,goals) if mode=="risk" else direct
        near=new/6
        for t,paid in enumerate(payouts(board,b,st.bank,robber),2):
            if t==7:
                continue
            after=tuple(x+y for x,y in zip(h,paid[seat]))
            near+=(6-abs(7-t))*payoff(after,goals)/36
    # Realize visible points, safe marginal income, and any port already
    # claimed by the action; never credit an imagined development draw.
    port=sum(income[i]*(4-bank_rate(board.ports,b,seat,i)) for i in range(5))
    depth=sum(min(x,3) for x in h)
    return 2.2*score(st,seat)+2.1*sum(income)+.30*port+.065*depth+2.4*near


class CashflowBot(WinningOfferBot):
    def __init__(self,*args,offer,mode):
        super().__init__(*args,offer=offer)
        self.mode=mode
        self.cashflow_edits=0

    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        if (locked or self.last_certificate or self.last_winning_quote or v.phase!="main" or
            v.offer is not None or a.kind not in KINDS or max(v.scores)>=9 or not 3<=v.scores[v.seat]<=7):
            return a
        base=self.score(v,a)
        if base>=100:
            return a
        menu=[]
        for c in v.actions:
            if c==a or c.kind not in KINDS or (a.kind in POINTS and c.kind not in POINTS):
                continue
            z=self.score(v,c)
            if z>=100:
                return a
            if z>=base-2.8:
                menu.append((c,z))
        if not menu:
            return a
        st=initial(v)
        def evaluated(c):
            return (prospects(v.board,v.robber,v.seat,leaf(v,st,c),
                              max(0,v.development_remaining-(c.kind=="buy")),self.mode)
                    + (.42 if c.kind=="buy" else 0.))
        ref=evaluated(a)
        best=a
        gain=.11
        for c,z in sorted(menu,key=lambda row:-row[1])[:5]:
            add=evaluated(c)-ref
            delta=z-base+1.25*add
            if add>0 and delta>gain:
                best,gain=c,delta
        self.cashflow_edits+=best!=a
        return best


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return CashflowBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),mode=settings(c["cashflow"]))
