"""Draft opening sites using exact short-horizon natural production probabilities."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite

from board import NEIGHBORS,TOUCHES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import BLOCK,board_features,legal_mask,pair_value,project,read_snake
from planning_trade_defense import DefenseBot,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from simulator import COSTS,SETUP,ZERO,bundle

TASKS=("road","settlement","city","buy")
FEATURES=tuple(f"{k}:{m}" for k in TASKS for m in ("afford4","afford8","gap8"))+(
    "ranked_pair","starting_cards","starting_road","starting_grain_ore","route_quality",
    "pair_floor","first_seat_city","second_pick_settlement","early_port_volume")
RADIUS2=tuple(tuple(sorted({o for v in ns for o in NEIGHBORS[v] if o!=i}))
              for i,ns in enumerate(NEIGHBORS))


@lru_cache(maxsize=8192)
def production_signature(board,first,second):
    """Bundle paid by each 2d6 result, with all tiles on that number co-paying."""
    payouts=[list(ZERO) for _ in range(13)]
    for site in (first,second):
        for t in TOUCHES[site]:
            r,n=board.resources[t],board.numbers[t]
            if r is not None and n and n!=7:
                payouts[n][r]+=1
    by_bundle=defaultdict(int)
    for n in range(2,13):
        by_bundle[tuple(payouts[n])]+=6-abs(7-n)
    return tuple(sorted(by_bundle.items()))


@lru_cache(maxsize=16384)
def project_cost(launch,payouts,cost):
    """Exact DP for an unspent hand: no stealing, trades, robber or early spending."""
    dims=[i for i,k in enumerate(cost) if k]
    goal=tuple(cost[i] for i in dims)
    probs=defaultdict(int)
    for outcome,n in payouts:
        p=tuple(outcome[i] for i in dims)
        probs[p]+=n
    groups=tuple(probs.items())
    init=tuple(min(cost[i],launch[i]) for i in dims)
    dist={init:1.}
    at4=0.
    for t in range(1,9):
        nxt=defaultdict(float)
        for h,p in dist.items():
            for delta,m in groups:
                a=tuple(min(goal[j],v+d) for j,(v,d) in enumerate(zip(h,delta)))
                nxt[a]+=p*m/36
        dist=nxt
        if t==4:at4=dist.get(goal,0.)
    return at4,dist.get(goal,0.),sum(p*sum(g-v for g,v in zip(goal,h)) for h,p in dist.items())/sum(goal)


def second_options(v,site,snake):
    profiles=board_features(v.board)
    first=next((i for i,b in enumerate(v.buildings) if b and b[0]==v.seat),None)
    mask=legal_mask(v.buildings)&~BLOCK[site]
    if first is not None:
        return [(first,site,mask)]
    n=sum(b is not None for b in v.buildings)
    later=SETUP[n+1:]
    if v.seat not in later:return []
    before=later[:later.index(v.seat)]
    occupied=[next((i for i,b in enumerate(v.buildings) if b and b[0]==s),None) for s in range(4)]
    occupied[v.seat]=site
    out=[]
    for style in ((0,1,2) if before else (0,)):
        after,_=project(profiles,mask,occupied,before,style)
        second=max((j for j in range(len(BLOCK)) if after&(1<<j)),
                   key=lambda j:pair_value(profiles,site,j,snake),default=None)
        if second is not None:
            out.append((site,second,after&~BLOCK[second]))
    return out


def exact_launch(board,site):
    return bundle([board.resources[t] for t in TOUCHES[site] if board.resources[t] is not None])


def finance(v,site,snake):
    p=board_features(v.board)
    rows=[]
    for first,second,mask in second_options(v,site,snake):
        launch=exact_launch(v.board,second)
        receipts=production_signature(v.board,first,second)
        cash=tuple(x for k in TASKS for x in project_cost(launch,receipts,COSTS[k]))
        pair=pair_value(p,first,second,snake)
        route=max((sum(p[t][0]) for t in set(RADIUS2[first])|set(RADIUS2[second]) if mask&(1<<t)),default=0)/12.
        ports=p[first][2]+p[second][2]
        yield_=[sum(n*x[r] for x,n in receipts)/36. for r in range(5)]
        volume=max((sum(yield_)/3 if r is None else yield_[r]/2 for r in ports),default=0)
        rows.append(cash+(pair,sum(launch)/3.,float(launch[0]>0 and launch[1]>0),
                          float(launch[3]>0 and launch[4]>0),route,pair,
                          cash[7]*float(v.seat<=1),cash[4]*float(site==second),volume))
    return tuple(min(z) if i==17 else sum(z)/len(rows) for i,z in enumerate(zip(*rows))) if rows else None


def options(bot,v,anchor):
    if v.phase!="setup_settlement" or anchor.kind!="settlement":
        return []
    a=finance(v,anchor.args[0],bot.lookahead)
    if a is None:return []
    base=bot.score(v,anchor)
    pool=sorted(((bot.score(v,b),b) for b in v.actions if b.kind=="settlement" and b!=anchor),
                key=lambda z:-z[0])[:8]
    out=[]
    for score,b in pool:
        if base-score>1.35:
            continue
        row=finance(v,b.args[0],bot.lookahead)
        if row is None or row[12]<a[12]-.72 or row[17]<a[17]-.95:
            continue
        d=tuple(x-y for x,y in zip(row,a))
        signal=max(d[j] for j in (0,1,3,4,6,7,9,10))
        if signal>.018:
            out.append((b,d,signal))
    return out


def read_cashflow(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid opening-cashflow checkpoint")
    w,f=cfg["weights"],cfg["floor"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(z) not in (int,float) or not isfinite(z) or abs(z)>10 for z in w):
        raise ValueError("Invalid opening cashflow weights")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=1:
        raise ValueError("Invalid opening cashflow floor")
    return tuple(w),f


class OpeningCashflowBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,cashflow):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.cashflow_weights,self.cashflow_floor=cashflow

    def choose(self,v):
        a=super().choose(v)
        ranked=((sum(x*y for x,y in zip(self.cashflow_weights,row)),signal,b)
                for b,row,signal in options(self,v,a))
        best=max(ranked,key=lambda t:t[:2],default=None)
        return best[2] if best and best[0]>self.cashflow_floor else a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-opening-cashflow-v1":
        return older(seed,seat,cfg)
    return OpeningCashflowBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                              read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                              read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                              read_defense(cfg["trade_defense"]),read_cashflow(cfg["opening_cashflow"]))
