"""Treat Maritime Trade and Plenty as small changes to the common resource supply."""
from functools import lru_cache
from math import isfinite
from board import TILES
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate,covers
from weighted_bot import build_deficit

ARCH="planning-bank-pressure-v1"
FEATURES=("bias","legacy_margin","relative_one_roll","relative_two_roll","restock_relative",
          "own_one_roll","own_two_roll","near_leader_one_roll","near_leader_two_roll",
          "changes_target_resource","ties_shared_claim","supply_floor","returned_supply",
          "own_goal_delta","own_ready_delta","owner_points","rival_points","is_plenty")

@lru_cache(maxsize=1024)
def claims(board,buildings,blocked):
    out=[[[0]*4 for _ in range(13)] for _ in range(5)]
    for tile,corners in enumerate(TILES):
        n=board.numbers[tile];r=board.resources[tile]
        if tile==blocked or not n or n==7 or r is None:continue
        for i in corners:
            if (b:=buildings[i]) is not None:out[r][n][b[0]]+=b[1]
    return tuple(tuple(tuple(row) for row in resources[2:13]) for resources in out)

def payments(stock,claim):
    owing=sum(claim)
    if owing<=stock:return claim
    if sum(bool(n) for n in claim)==1:return tuple(min(n,stock) for n in claim)
    return (0,0,0,0)

DICE=(1,2,3,4,5,6,5,4,3,2,1)

@lru_cache(maxsize=24576)
def curve(table,stock):
    """Exact expected claims over the next two rolls with all else fixed."""
    first=[0.]*4;second=[0.]*4;carried={}
    for claim,m in zip(table,DICE):
        v=payments(stock,claim)
        rest=stock-sum(v)
        carried[rest]=carried.get(rest,0)+m
        for p in range(4):first[p]+=m*v[p]/36
    for rest,path in carried.items():
        for claim,m in zip(table,DICE):
            v=payments(rest,claim)
            for p in range(4):second[p]+=path*m*v[p]/1296
    return tuple(first),tuple(second)

def stocks(v,a):
    if a.kind=="bank":
        give,take=a.args
        rate=bank_rate(v.board.ports,v.buildings,v.seat,give)
        d=tuple(rate*(i==give)-(i==take) for i in range(5))
    elif a.kind=="plenty":d=tuple(-n for n in a.args)
    else:raise ValueError("Not a bank pressure action")
    return tuple(n+k for n,k in zip(v.bank,d)),tuple(n-k for n,k in zip(v.hand,d))

def compare(v,a,b,margin,table=None):
    p=v.seat; b0,h0=stocks(v,a);b1,h1=stocks(v,b)
    table=claims(v.board,v.buildings,v.robber) if table is None else table
    peers=sorted((q for q in range(4) if q!=p),key=lambda q:(-v.scores[q],(q-p)%4))
    weights={q:.45+.06*max(0,v.scores[q]-4) for q in peers}
    new1=[0.]*4;new2=[0.]*4;newr=[0.]*4; shared=0.;tight=0.;returned=0.
    for r,(old,new) in enumerate(zip(b0,b1)):
        if old==new:continue
        cc=table[r]
        bound=max(map(sum,cc))
        if min(old,new)>=2*bound or not bound:continue
        a1,a2=curve(cc,old);c1,c2=curve(cc,new)
        s0=curve(cc,min(19,old+1))[0];s1=curve(cc,min(19,new+1))[0]
        for q in range(4):
            new1[q]+=c1[q]-a1[q]
            new2[q]+=c2[q]-a2[q]
            newr[q]+=s1[q]-s0[q]
        for d,need in zip(DICE,cc):
            n=sum(need)
            if min(old,new)<n<=max(old,new) and sum(bool(j) for j in need)>1:
                shared+=d/36
        tight+=float(new<old and new<=1)-float(old<new and old<=1)
        returned+=float(new>old and old<bound)
    def relative(vals):
        return vals[p]-sum(weights[q]*vals[q] for q in peers)
    ival,jval,rval=relative(new1),relative(new2),relative(newr)
    # Require a material relative supply effect. A smaller bank alone is
    # never a reason to starve the focal player or expend valuable cards.
    if ival+.60*jval+.35*rval<.07 or ival+.7*jval<.015:return ()
    goals=[COSTS[k] for k in possible_builds(v,p) if k in ("city","settlement")]
    if v.development_remaining:goals.append(COSTS["buy"])
    d0=min((build_deficit(h0,c) for c in goals),default=0)
    d1=min((build_deficit(h1,c) for c in goals),default=0)
    ready=sum(covers(h1,c)-covers(h0,c) for c in goals)
    leader=peers[0]
    return (1.,margin/4,ival,jval,rval,new1[p],new2[p],-new1[leader],-new2[leader],
            sum(n<m for n,m in zip(b1,b0))/2,shared,tight/2,returned/2,
            (d0-d1)/3,ready/2,v.scores[p]/9,v.scores[leader]/9,float(a.kind=="plenty"))

def menu(bot,v,a,pending=False):
    if (pending or bot.last_certificate or bot.last_winning_quote or a.kind not in ("plenty","bank")
        or v.phase!="main" or v.offer is not None or active_seat(v)!=v.seat or
        not 3<=v.scores[v.seat]<=9 or not 12<=v.turn<=125):
        return ()
    b0,_=stocks(v,a)
    table=claims(v.board,v.buildings,v.robber)
    if min(b0)>max(sum(q) for resource in table for q in resource)*2:return ()
    rank=bot.score(v,a)
    if rank>=100:return ()
    rows=[]
    for b in v.actions:
        if b.kind!=a.kind or b==a:continue
        s=bot.score(v,b)
        if not rank-2.85<=s<100:continue
        x=compare(v,a,b,s-rank,table)
        if x:rows.append((b,x))
    return tuple(rows)

def configure(data):
    if not isinstance(data,dict) or set(data)!={"weights","floor"}:raise ValueError("Invalid bank pressure")
    w,f=data["weights"],data["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (float,int) or not isfinite(x)
        or abs(x)>20 for x in w) or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=1):
        raise ValueError("Invalid bank pressure coefficients")
    return tuple(w),f

class BankPressureBot(WinningOfferBot):
    def __init__(self,*args,offer,bank_pressure):
        super().__init__(*args,offer=offer)
        self.bank_pressure=bank_pressure
        self.shadow_off=False
        self.queries=0
        self.adjusted=0
        self.last_pressure=()

    def choose(self,v):
        self.last_pressure=()
        pending=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        w,f=self.bank_pressure
        if not any(w) or self.shadow_off:return a
        options=menu(self,v,a,pending)
        if not options:return a
        self.queries+=1
        def value(item):return sum(k*x for k,x in zip(w,item[1]))
        best=max(options,key=value)
        if value(best)<=f:return a
        self.adjusted+=1
        self.last_pressure=(a,best[0],best[1])
        return best[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return BankPressureBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),bank_pressure=configure(cfg["bank_pressure"]))
