"""Value legal two-purchase portfolios by their next-turn earning potential."""
from dataclasses import dataclass,fields,replace
from functools import lru_cache
from collections import Counter
from math import isfinite

from board import INCIDENT,TILES,TOUCHES,settlement_site_open
from planning_certified_finish import initial,steps,advance,score
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,read_offer,read_commit,
    parameters,read_cards,read_counter,read_monopoly,read_premium,read_snake,read_defense)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_deficit

SPEND=("city","settlement","road","bank","buy")
BANK=Action("end")


@dataclass(frozen=True)
class Frontier:
    readiness: float
    production: float
    option: float
    development: float
    threshold: float
    bank: int


def configure(d):
    if not isinstance(d,dict) or set(d)!={x.name for x in fields(Frontier)}:
        raise ValueError("Invalid spend-frontier model")
    if any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=8 for v in d.values()):
        raise ValueError("Invalid spend-frontier coefficients")
    if type(d["bank"]) is not int or d["bank"] not in (0,1):
        raise ValueError("Invalid bank mode")
    return Frontier(**d)


@lru_cache(maxsize=4096)
def successors(board,buildings,roads,seat):
    def quality(site):
        return sum(6-abs(7-board.numbers[t]) for t in TOUCHES[site] if board.numbers[t])/15
    cities=[quality(i) for i,b in enumerate(buildings) if b==(seat,1)]
    settlements=[quality(i) for i,b in enumerate(buildings) if b is None
                 and any(roads[e]==seat for e in INCIDENT[i]) and settlement_site_open(buildings,i)]
    opts=[]
    if cities and buildings.count((seat,2))<4:
        opts.append(("city",max(cities)))
    if settlements and buildings.count((seat,1))<5:
        opts.append(("settlement",max(settlements)))
    return tuple(opts)


ZERO=(0,)*5
CAP=(1,1,1,2,3)

@lru_cache(maxsize=8192)
def draws(board,buildings,bank,seat,robber):
    """Public claims of each seat. Exact one-roll shortage rule, frozen position."""
    claims=[[[0]*5 for _ in range(4)] for _ in range(13)]
    for i,corners in enumerate(TILES):
        n,r=board.numbers[i],board.resources[i]
        if i==robber or not n:continue
        for vertex in corners:
            p=buildings[vertex]
            if p:claims[n][p[0]][r]+=p[1]
    hist=Counter()
    for n in range(2,13):
        x=[]
        for r,supply in enumerate(bank):
            due=[c[r] for c in claims[n] if c[r]]
            own=claims[n][seat][r]
            x.append(own if sum(due)<=supply else (min(own,supply) if len(due)==1 else 0))
        hist[tuple(x)]+=6-abs(7-n)
    return tuple(sorted(hist.items()))


@lru_cache(maxsize=8192)
def horizon(hist,rolls):
    """Joint income over known turn distance, holding bank/board fixed."""
    mass={ZERO:1}
    for _ in range(rolls):
        then=Counter()
        for a,w in mass.items():
            for b,v in hist:
                then[tuple(min(l,x+y) for l,x,y in zip(CAP,a,b))]+=w*v
        mass=then
    den=36**rolls
    return tuple((a,z/den) for a,z in sorted(mass.items()))


@lru_cache(maxsize=8192)
def positions(board,buildings,roads,seat,robber):
    rates=[0.]*5
    for i,b in enumerate(buildings):
        if b is None or b[0]!=seat:continue
        for t in TOUCHES[i]:
            n=board.numbers[t]
            if n:rates[board.resources[t]]+=(6-abs(7-n))*b[1]*(.48 if t==robber else 1.)/36.
    prod=sum(x/(1.+.85*x) for x in rates)
    rates=tuple(rates)
    goals=successors(board,buildings,roads,seat)
    port=max((min(.8,rates[r])*(4-bank_rate(board.ports,buildings,seat,r))/3 for r in range(5)),default=0.)
    def quality(v):
        return sum(6-abs(7-board.numbers[t]) for t in TOUCHES[v] if board.numbers[t])/15.
    expandable=max((quality(v) for v,b in enumerate(buildings) if b is None and
                   any(roads[e]==seat for e in INCIDENT[v]) and settlement_site_open(buildings,v)),default=0.)
    return prod,port,goals,expandable


@lru_cache(maxsize=32768)
def reserve_value(board,buildings,roads,bank,hand,seat,robber):
    _,_,goals,_=positions(board,buildings,roads,seat,robber)
    if not goals:return 0.
    targets=[(COSTS[k],.82+.36*q) for k,q in goals]
    # Exact joint resource receipts on a frozen board and capped stock map.
    # Sevens are treated as zero income here, not as predicted discards/steals.
    receipts=horizon(draws(board,buildings,bank,seat,robber),4)
    return sum(w*max(val/(1+build_deficit(tuple(x+y for x,y in zip(hand,cards)),cost))**2
                       for cost,val in targets) for cards,w in receipts)


def apply(node,view,action):
    state,bought=node
    seat=view.seat
    if action.kind=="buy":
        assert bought<view.development_remaining and covers(state.hand,COSTS["buy"])
        return replace(state,hand=change(state.hand,give=COSTS["buy"]),
                       bank=change(state.bank,take=COSTS["buy"])),bought+1
    return advance(state,seat,view.board,action),bought


def select(bot,v,anchor):
    weights=bot.frontier
    start=(initial(v),0)
    s=v.seat
    def lite(node):
        st,bought=node
        prod,port,_g,site=positions(v.board,st.buildings,st.roads,s,v.robber)
        bankable=any(h>=bank_rate(v.board.ports,st.buildings,s,r) for r,h in enumerate(st.hand))
        return (2.8*score(st,s)+weights.production*prod+weights.option*(site+port*.5)+
                weights.development*bought+.13*sum(min(4,h) for h in st.hand)+.14*bankable)
    def merit(node):
        st,_=node
        val=lite(node)+weights.readiness*reserve_value(v.board,st.buildings,st.roads,st.bank,st.hand,s,v.robber)
        if sum(st.hand)>7:val-=.12*(sum(st.hand)-7)
        return val
    firsts={BANK:start}
    grouped={}
    for act in v.actions:
        if act.kind in SPEND and (act.kind!="bank" or weights.bank):
            nxt=apply(start,v,act)
            grouped.setdefault(act.kind,[]).append((lite(nxt),act.args,act,nxt))
    for name,group in grouped.items():
        for _,_,a,node in sorted(group,reverse=True)[:(4 if name=="road" else 3)]:
            firsts[a]=node
    if anchor not in firsts:firsts[anchor]=apply(start,v,anchor) if anchor!=BANK else start
    result={}
    for a,node in firsts.items():
        fallback=(merit(node),())
        if a==BANK or a.kind=="buy" or score(node[0],s)>=10:
            result[a]=fallback
            continue
        state,bought=node
        second=[b for b in steps(state,s,v.board,bank=False) if b.kind in ("city","settlement","road")]
        if v.development_remaining>bought and covers(state.hand,COSTS["buy"]):second.append(Action("buy"))
        ranked=[]
        for b in second:
            nxt=apply(node,v,b)
            ranked.append((lite(nxt),b.kind,b.args,b,nxt))
        # Price a bank conversion only if the second legal action actually
        # realizes new assets; never chase a bank-to-bank sequence.
        if a.kind=="bank" and a!=anchor and not ranked:continue
        for _,_,_,b,nxt in sorted(ranked,reverse=True)[:4]:
            score_now=merit(nxt)-.13
            if score_now>fallback[0]:
                fallback=(score_now,(b,))
        result[a]=fallback
    chosen=max(result,key=lambda k:(result[k][0],k==anchor,k.kind,k.args))
    lead=result[chosen][0]-result[anchor][0]
    return (chosen,result[chosen][1],lead) if chosen!=anchor and lead>weights.threshold else ()


class SpendFrontierBot(WinningOfferBot):
    def __init__(self,*args,offer,frontier):
        super().__init__(*args,offer=offer)
        self.frontier=frontier
        self.frontier_queue=()
        self.frontier_turn=-1
        self.last_frontier=()

    def choose(self,v):
        self.last_frontier=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and
                       self.cert_queue[0] in v.actions and v.offer is None)
        anchor=super().choose(v)
        if (v.phase!="main" or v.offer or active_seat(v)!=v.seat or protected or
            self.last_certificate or self.last_winning_quote or anchor.kind not in (*SPEND,"end")):
            self.frontier_queue=()
            return anchor
        if self.frontier_queue and v.turn==self.frontier_turn and self.frontier_queue[0] in v.actions:
            a,*rest=self.frontier_queue
            self.frontier_queue=tuple(rest)
            self.last_frontier=(anchor,a,(),0.,"follow")
            return a
        self.frontier_queue=()
        if not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9 or sum(v.hand)<4:
            return anchor
        if not any(x.kind in ("city","settlement","road","bank") for x in v.actions):
            return anchor
        chosen=select(self,v,anchor)
        if not chosen:return anchor
        a,tail,lead=chosen
        self.frontier_turn=v.turn
        self.frontier_queue=tail
        self.last_frontier=(anchor,a,tail,lead,"start")
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-spend-frontier-v1":return older(seed,seat,cfg)
    return SpendFrontierBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),frontier=configure(cfg["spend_frontier"]))
