"""Replace a flat trade surcharge with four-seat replenishment estimates."""
from collections import deque
from math import isfinite, log1p
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import COSTS, bank_rate, covers
from resource_tracker import change

ARCH="planning-replenishment-v1"
MODES=("structure","observed","shuffled")


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"scale","opponent","mode"}:
        raise ValueError("Invalid replenishment settings")
    s,t,m=raw["scale"],raw["opponent"],raw["mode"]
    if any(type(i) not in (int,float) or not isfinite(i) for i in (s,t)) or not 0<=s<=3 or not 0<=t<=3 or m not in MODES:
        raise ValueError("Invalid replenishment range")
    return s,t,m


def roll_income(events):
    """One public production batch; setup and Plenty are not rolled income."""
    if not any(e.kind=="roll" for e in events):
        return None
    earns=[[0]*5 for _ in range(4)]
    for e in events:
        if e.kind=="gain":
            p,cards=e.data
            for r,n in enumerate(cards):
                earns[p][r]+=n
    return tuple(tuple(c) for c in earns)


def shadow_prices(v, rows, mode):
    rates=production(v.board,v.buildings,v.robber)
    n=len(rows)
    output=[]
    for s in range(4):
        income=rates[s]
        if mode!="structure":
            q=(s+1)%4 if mode=="shuffled" else s
            # 12 pseudo-rolls shrink short streaks toward public structural rates.
            income=tuple((12*base+sum(row[q][r] for row in rows))/(12+n)
                         for r,base in enumerate(income))
        px=[]
        for r,mu in enumerate(income):
            rate=bank_rate(v.board.ports,v.buildings,s,r)
            # Best per-roll replenishment route is natural production or trading a
            # more plentiful commodity at its actual player-specific port rate.
            alternative=max((income[i]/bank_rate(v.board.ports,v.buildings,s,i)
                             for i in range(5) if i!=r and v.bank[r]),default=0.)
            access=max(mu,alternative)
            px.append(-log1p(5*access) + .07*(4-rate))
        mid=sum(px)/5
        output.append(tuple(x-mid for x in px))
    return tuple(output)


class ReplenishmentBot(WinningOfferBot):
    def __init__(self,*args,offer,replenish):
        super().__init__(*args,offer=offer)
        self.replenish=replenish
        self.replenish_rows=deque(maxlen=16)
        self.replenish_key=None
        self.replenish_prices=()
        self.replenish_off=False

    def observe(self,v):
        super().observe(v)
        income=roll_income(v.events)
        if income is not None:
            self.replenish_rows.append(income)
            self.replenish_key=None

    def adjustment(self,v,rival,give,take):
        if self.replenish_off or rival is None or rival==v.seat:
            return 0.
        p=v.seat
        s,t,mode=self.replenish
        # A same-turn win certificate takes priority upstream; also avoid
        # discouraging an immediate tangible player project at nine points.
        if v.scores[p]>=9:
            h=change(v.hand,give,take)
            if any(covers(h,COSTS[k]) and not covers(v.hand,COSTS[k])
                   for k in ("city","settlement")):
                return 0.
        key=(v.board,v.buildings,v.robber,v.bank)
        if key!=self.replenish_key:
            self.replenish_prices=shadow_prices(v,self.replenish_rows,mode)
            self.replenish_key=key
        delta=tuple(x-y for x,y in zip(take,give))
        my=sum(x*w for x,w in zip(delta,self.replenish_prices[p]))
        their=sum(-x*w for x,w in zip(delta,self.replenish_prices[rival]))
        pressure=min(1.5,max(.5,1.+(v.scores[rival]-v.scores[p])*.12))
        # Equal counts can still transfer the initiative; never treat bank
        # exchange or a hidden resource as an observed rival trade.
        return s*my-t*pressure*their

    def exchange_value(self,v,rival,give,take):
        return super().exchange_value(v,rival,give,take)+self.adjustment(v,rival,give,take)

    def own_value(self,v,rival,give,take):
        # The incumbent implementation explicitly calls its parent rather than
        # virtual self.exchange_value, so this is one, not two, adjustments.
        return super().own_value(v,rival,give,take)+self.adjustment(v,rival,give,take)


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return ReplenishmentBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),replenish=configure(cfg["replenishment"]))
