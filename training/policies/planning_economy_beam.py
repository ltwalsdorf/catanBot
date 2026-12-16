"""Select deterministic whole-turn economic plans before spending shared resources."""
from functools import lru_cache
from math import isfinite

from board import INCIDENT, settlement_site_open
from planning_certified_finish import advance,initial,score,steps
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import build_deficit

ARCH="planning-economy-beam-v1"
KINDS=("settlement","city","road","bank","end")


@lru_cache(maxsize=12000)
def access(b,r,seat):
    if b.count((seat,1))>=5:return ()
    return tuple(v for v,x in enumerate(b) if x is None and settlement_site_open(b,v)
                 and any(r[e]==seat for e in INCIDENT[v]))


def value(v,state):
    """Public leaf utility; charges actual inventory, never a hidden draw or trade."""
    p=v.seat
    b,r,h=state.buildings,state.roads,state.hand
    point=score(state,p)
    if point>=10:return 80.
    inc=production(v.board,b,v.robber)[p]
    sites=access(b,r,p)
    recipes=tuple(COSTS[k] for k,eligible in (
        ("city",b.count((p,2))<4 and b.count((p,1))>0),
        ("settlement",bool(sites)),("buy",v.development_remaining>0)) if eligible)
    dist=min((build_deficit(h,c) for c in recipes),default=5)
    # Retained cards are fungible only when production / controlled ports
    # support the hand. The eighth card adds no unqualified reserve credit.
    spare=sum(min(4,n)*(.15+.08/(1+4*inc[i])) for i,n in enumerate(h))
    scarcity=sum(rates/(.10+rates) for rates in inc)
    port=sum(inc[i]*(4-bank_rate(v.board.ports,b,p,i)) for i in range(5))
    risk=.22*max(0,sum(h)-7)
    return (2.2*point+2.9*sum(inc)+.40*scarcity+.50*port+.23*min(2,len(sites))+
            spare+.82/(1+dist)-risk)


def merits(v,root,firsts,depth,beam=4):
    p=v.seat
    ranked={}
    for a in firsts:
        origin=root if a.kind=="end" else advance(root,p,v.board,a)
        best=value(v,origin)
        seeds=[origin]
        visited={origin}
        for _ in range(1,depth if a.kind!="end" else 1):
            nxt=[]
            for state in seeds:
                if score(state,p)>=10:continue
                for action in steps(state,p,v.board,bank=True):
                    node=advance(state,p,v.board,action)
                    if node in visited:continue
                    visited.add(node)
                    x=value(v,node)
                    nxt.append((x,node))
                    best=max(best,x)
            if not nxt:break
            seeds=[z for _,z in sorted(nxt,key=lambda z:z[0],reverse=True)[:beam]]
        ranked[a]=best
    return ranked


def alternatives(bot,v,a,queued):
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
            or v.offer is not None or a.kind not in KINDS or not 3<=v.scores[v.seat]<=8 or v.turn<8):
        return ()
    old=bot.score(v,a)
    if old>=100:return ()
    reserve=[]
    for b in v.actions:
        if b==a or b.kind not in KINDS:continue
        s=bot.score(v,b)
        if s>=100:return ()
        if s>=old-3.25:reserve.append((b,s-old))
    reserve.sort(key=lambda z:(-z[1],z[0].kind,z[0].args))
    return ((a,0.),*reserve[:5]) if reserve else ()


def decide(v,root,menu,depth,w):
    a=menu[0][0]
    scores=merits(v,root,[b for b,_ in menu],depth)
    base=scores[a]
    best,gap=max(menu,key=lambda r:r[1]+w*(scores[r[0]]-base))
    margin=gap+w*(scores[best]-base)
    return (best if margin>.08 else a),margin


def configure(c):
    if not isinstance(c,dict) or set(c)!={"depth","weight"}:
        raise ValueError("Invalid economy beam fields")
    d,w=c["depth"],c["weight"]
    if type(d) is not int or d not in (1,3) or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=3:
        raise ValueError("Invalid economy beam configuration")
    return d,w


class EconomyBeamBot(WinningOfferBot):
    def __init__(self,*args,offer,economy_beam):
        super().__init__(*args,offer=offer)
        self.economy_beam=economy_beam
        self.beam_info=None
        self.beam_turn=-1

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.beam_info=None
        d,w=self.economy_beam
        if not w or self.beam_turn==v.turn:return a
        options=alternatives(self,v,a,queued)
        if not options:return a
        b,margin=decide(v,initial(v),options,d,w)
        if a!=b:self.beam_turn=v.turn
        self.beam_info=a,b,margin
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return EconomyBeamBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),economy_beam=configure(c["economy_beam"]))
