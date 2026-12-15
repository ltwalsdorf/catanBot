"""Value starting ports by conversions that fund an actual early recipe."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite

from board import EDGES, NEIGHBORS, TOUCHES
from planning_snake import BLOCK,board_features,legal_mask,pair_value
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bundle

ARCH="planning-launch-exchange-v1"
ROUTE=tuple(a+b for a,b in zip(COSTS["road"],COSTS["settlement"]))
RECIPES=(("city",COSTS["city"],1.),("route",ROUTE,.90),("buy",COSTS["buy"],.35))
ADJ_EDGES=tuple(tuple((i,b if a==v else a) for i,(a,b) in enumerate(EDGES) if v in (a,b))
                for v in range(len(NEIGHBORS)))


@lru_cache(maxsize=256)
def distribution(board,first,second):
    """Exact six-roll distribution, with simultaneous whole-number payouts."""
    init=bundle([board.resources[t] for t in TOUCHES[second] if board.resources[t] is not None])
    groups=defaultdict(int)
    for n in range(2,13):
        outcome=[0]*5
        for v in (first,second):
            for t in TOUCHES[v]:
                if n==board.numbers[t] and board.resources[t] is not None:
                    outcome[board.resources[t]]+=1
        groups[tuple(outcome)]+=6-abs(7-n)
    states={init:1}
    for _ in range(6):
        nxt=defaultdict(int)
        for (a,b,c,d,e),count in states.items():
            for (f,g,h,i,j),weight in groups.items():
                nxt[a+f,b+g,c+h,d+i,e+j]+=count*weight
        states=nxt
    assert sum(states.values())==36**6
    return tuple(states.items())


def fund(hand,cost,rates):
    missing=0
    payment=False
    for have,need,rate in zip(hand,cost,rates):
        if have<need:
            missing+=need-have
            if missing>1:return False
        elif have-need>=rate:
            payment=True
    return missing==0 or payment


def rates_of(ports):
    return tuple(2 if i in ports else 3 if None in ports else 4 for i in range(5))


def route_access(v,first,second):
    """At least one geometric route reachable with one paid road after setup."""
    mask=legal_mask(v.buildings)&~BLOCK[second]
    def free_extension(u):
        return any(v.roads[e] is None and (mask&(1<<k)) for e,k in ADJ_EDGES[u])
    return (any(v.roads[e]==v.seat and not v.buildings[u] and free_extension(u)
                for e,u in ADJ_EDGES[first])
            or any(v.roads[e] is None and not v.buildings[u] and free_extension(u)
                   for e,u in ADJ_EDGES[second]))


@lru_cache(maxsize=4096)
def finance(board,first,second,route):
    profiles=board_features(board)
    rates=rates_of(profiles[first][2]+profiles[second][2])
    normal=(4,)*5
    recipes=tuple((c,x) for k,c,x in RECIPES if k!="route" or route)
    bank=port=0.
    for hand,count in distribution(board,first,second):
        b=next((x for c,x in recipes if fund(hand,c,normal)),0.)
        p=b if rates==normal else next((x for c,x in recipes if fund(hand,c,rates)),0.)
        bank+=b*count;port+=p*count
    n=36**6
    return bank/n,port/n


def menu(bot,v,anchor):
    if v.phase!="setup_settlement" or anchor.kind!="settlement":
        return ()
    own=[i for i,b in enumerate(v.buildings) if b and b[0]==v.seat]
    if len(own)!=1:return ()
    first=own[0]
    profiles=board_features(v.board)
    p=bot.lookahead
    def base(move):
        return bot.score(v,move)+p.forecast*pair_value(profiles,first,move.args[0],p)
    ref=base(anchor)
    choices=[(b,s) for b,s in sorted(((b,base(b)) for b in v.actions if b.kind=="settlement" and b!=anchor),
                  key=lambda z:(-z[1],z[0].args))[:8] if s>=ref-2.]
    if not choices or (not profiles[first][2] and not any(profiles[b.args[0]][2] for b,_ in [(anchor,ref),*choices])):
        return ()
    def value(a):
        j=a.args[0]
        return finance(v.board,first,j,bool(route_access(v,first,j)))
    bank,port=value(anchor)
    return tuple((b,s-ref,nb-bank,np-port,np-nb-(port-bank))
                 for b,s in choices for nb,np in (value(b),))


def select(anchor,menu,weight,mode):
    j=2 if mode=="bank" else 3
    best=max(menu,key=lambda row:(row[1]+weight*row[j],row[0].args),default=None)
    if not best or best[j]<=0 or best[1]+weight*best[j]<=.015:
        return anchor,None
    return best[0],best


def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weight"}:
        raise ValueError("Invalid launch exchange fields")
    mode,w=c["mode"],c["weight"]
    if mode not in ("port","bank") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid launch exchange coefficients")
    return mode,w


class LaunchExchangeBot(WinningOfferBot):
    def __init__(self,*args,offer,launch_exchange):
        super().__init__(*args,offer=offer)
        self.launch_exchange=launch_exchange
        self.exchange_info=None

    def choose(self,v):
        self.exchange_info=None
        a=super().choose(v)
        mode,w=self.launch_exchange
        if not w:return a
        rows=menu(self,v,a)
        if rows:
            b,details=select(a,rows,w,mode)
            self.exchange_info=(a,b,details)
            return b
        return a


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return LaunchExchangeBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),launch_exchange=configure(c["launch_exchange"]))
