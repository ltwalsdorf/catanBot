"""Compare concrete build affordability after shared finite-bank production."""
from functools import lru_cache
from math import isfinite
from planning_bank_pressure import claims,payments,DICE
from planning_certified_finish import advance,initial
from planning_dense_residual import eligible
from planning_dense_value import candidates
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import position_build_objectives

ARCH="planning-stock-projects-v1"
ROLLS=tuple((i,w/30) for i,w in enumerate(DICE) if i!=5)

def projection(table,stock,i,seat,finite):
    paid=[payments(stock[r],t[i]) if finite else t[i] for r,t in enumerate(table)]
    return tuple(q[seat] for q in paid),tuple(n-sum(q) if finite else n for n,q in zip(stock,paid))

def ready(hand,stock,goals,rates):
    def one(c):
        need=[max(0,n-h) for h,n in zip(hand,c)]
        d=sum(need)
        if d==0:return 1.
        if d==1:
            k=need.index(1)
            if stock[k]>0 and any(i!=k and h-c[i]>=rates[i] for i,h in enumerate(hand)):
                return .86
        return .22/(1+d)
    return max((one(c)*w for c,w in goals),default=0.)

@lru_cache(maxsize=8192)
def horizon(table,stock,hand,goals,rates,seat,finite):
    # Condition on production rolls: a 7 would alter the board/hand and is not
    # asserted to follow this static financial projection.
    v0=ready(hand,stock,goals,rates)
    v1=v2=0.
    for i,p in ROLLS:
        add,stock1=projection(table,stock,i,seat,finite)
        h1=tuple(h+n for h,n in zip(hand,add))
        v1+=p*ready(h1,stock1,goals,rates)
        for j,q in ROLLS:
            plus,stock2=projection(table,stock1,j,seat,finite)
            h2=tuple(h+n for h,n in zip(h1,plus))
            v2+=p*q*ready(h2,stock2,goals,rates)
    return .24*v0+.44*v1+.32*v2

def value(v,x,finite):
    p=v.seat
    table=claims(v.board,x.buildings,v.robber)
    options=position_build_objectives(x.buildings,x.roads,p)
    goals=tuple((COSTS[k],1.) for k,w in options if k in ("city","settlement") and w>=4)
    if v.development_remaining:goals+=((COSTS["buy"],.22),)
    rates=tuple(bank_rate(v.board.ports,x.buildings,p,i) for i in range(5))
    stock=x.bank
    if not finite:
        # Infinite control also keeps destination cards available at the port.
        stock=(19,)*5
    return horizon(table,stock,x.hand,goals,rates,p,finite)

def menu(bot,v,a):
    # No extra computation when two payouts and a single conversion could
    # not exhaust any stack, even after a candidate spends or gains cards.
    cl=claims(v.board,v.buildings,v.robber)
    if all(n>2*(max(map(sum,q))+3)+1 for n,q in zip(v.bank,cl)):return ()
    opts=candidates(bot,v,a)
    if not opts:return ()
    root=initial(v)
    bs=advance(root,v.seat,v.board,a)
    picks=[(a,0.,bs)]
    for gap,b in sorted(opts,key=lambda z:-z[0])[:4]:
        picks.append((b,gap,advance(root,v.seat,v.board,b)))
    return tuple((a,gap,value(v,x,True),value(v,x,False)) for a,gap,x in picks)

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"finite","scale","floor"} or type(raw["finite"]) is not bool:
        raise ValueError("Invalid stock project model")
    s,f=raw["scale"],raw["floor"]
    if (any(type(x) not in (int,float) or not isfinite(x) for x in (s,f)) or not 0<=s<=7 or not 0<=f<=.5):
        raise ValueError("Invalid stock project range")
    return raw["finite"],s,f

def selection(rows,scale,floor,index):
    base=rows[0]
    gain,b=max(((gap+scale*(row[index]-base[index]),row[0]) for row in rows[1:] for gap in (row[1],)),
               key=lambda z:z[0])
    return (b if gain>floor else base[0]),gain

class StockProjectBot(WinningOfferBot):
    def __init__(self,*args,offer,stock_project):
        super().__init__(*args,offer=offer)
        self.stock_project=stock_project
        self.stock_info=None
        self.stock_turn=None
    def choose(self,v):
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.stock_info=None
        if self.stock_turn==v.turn or not eligible(self,v,a,locked):return a
        rows=menu(self,v,a)
        if not rows:return a
        f,s,threshold=self.stock_project
        finite,g1=selection(rows,s,threshold,2)
        unlimited,g2=selection(rows,s,threshold,3)
        b=finite if f else unlimited
        if b!=a:self.stock_turn=v.turn
        deficit=max(abs((r[2]-r[3])-(rows[0][2]-rows[0][3])) for r in rows[1:])
        self.stock_info=(a,b,finite,unlimited,g1,g2,deficit)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return StockProjectBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),stock_project=configure(cfg["stock_projects"]))
