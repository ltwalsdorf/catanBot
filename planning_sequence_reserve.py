"""Value a real two-action build sequence, including newly legal second moves."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from board import INCIDENT,NEIGHBORS,POINTS
from planning_certified_finish import initial,advance,score
from planning_dense_value import candidates
from planning_shared_reserve import recipes
from planning_spend_frontier import draws
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,ZERO,available_road_sites

ARCH="planning-sequence-reserve-v1"
GAINS=(.8,2.4,5.)
MOVES=("end","road","settlement","city","bank")


def sum_cost(a,b):
    return tuple(x+y for x,y in zip(COSTS[a],COSTS[b]))


@lru_cache(maxsize=9000)
def sites(b,r,p):
    return tuple(j for j in range(len(POINTS)) if b[j] is None and all(b[n] is None for n in NEIGHBORS[j])
                 and any(r[e]==p for e in INCIDENT[j]))


@lru_cache(maxsize=9000)
def projects(b,r,p,mode):
    """Set of physically distinct spend types; no hypothetical invented stock."""
    single,pairs=recipes(b,r,p)
    out={(sum_cost(a,z),2) for a,z in pairs}
    if mode==2:
        # A city returns a settlement piece to supply before the next action.
        current=sites(b,r,p)
        ss=b.count((p,1))
        cities=b.count((p,2))
        if cities<4 and current and (("city" in single and ss==5) or ss==0):
            out.add((sum_cost("city","settlement"),2))
        if ss<5:
            # Credit reserve for a road only when placing it increases the
            # usable settlement menu; pre-existing locations do not qualify.
            present=set(current)
            for e in available_road_sites(b,r,p):
                if set(sites(b,r[:e]+(p,)+r[e+1:],p))-present:
                    out.add((sum_cost("road","settlement"),1))
                    break
    return single,tuple(sorted(out))


def gap(h,c):
    return sum(max(0,b-a) for a,b in zip(h,c))


@lru_cache(maxsize=4200)
def income(hist,cap):
    mass={ZERO:1}
    for _ in range(4):
        nxt=Counter()
        for x,p in mass.items():
            for a,q in hist:
                nxt[tuple(min(k,i+j) for k,i,j in zip(cap,x,a))]+=p*q
        mass=nxt
    return tuple((x,p/36**4) for x,p in mass.items())


@lru_cache(maxsize=12000)
def potential(hist,hand,single,pairs):
    if not pairs:return 0.
    all_costs=tuple(COSTS[k] for k in single)+tuple(c for c,_ in pairs)
    cap=tuple(max(0,max(c[i] for c in all_costs)-hold) for i,hold in enumerate(hand))
    def worth(h):
        u=max((.28/(1+gap(h,COSTS[k])) for k in single),default=0.)
        v=max(((.74 if n==2 else .49)/(1+gap(h,c)) for c,n in pairs),default=0.)
        return max(0.,v-u*.5)
    expected=sum(w*worth(tuple(a+b for a,b in zip(hand,receipt))) for receipt,w in income(hist,cap))
    return .30*worth(hand)+.70*expected


def options(bot,v,a,locked):
    if (locked or v.phase!="main" or v.offer is not None or v.seat!=active_seat(v)
            or a.kind not in MOVES or not 6<=v.turn<=96 or max(v.scores)>=9
            or bot.last_certificate or bot.last_winning_quote):
        return ()
    opts=[(g,b) for g,b in candidates(bot,v,a) if b.kind in MOVES]
    if not opts:return ()
    p=v.seat
    root=initial(v)
    first=root if a.kind=="end" else advance(root,p,v.board,a)
    def value(st):
        hist=draws(v.board,st.buildings,st.bank,p,v.robber)
        return tuple(potential(hist,st.hand,*projects(st.buildings,st.roads,p,m)) for m in (1,2))
    x=value(first)
    rows=[]
    for margin,b in opts:
        st=root if b.kind=="end" else advance(root,p,v.board,b)
        # Do not trade away an immediately real point or road award.
        if score(st,p)<score(first,p):continue
        y=value(st)
        rows.append((b,margin,tuple(u-w for u,w in zip(y,x))))
    return tuple(rows)


def decision(a,rows,mode,gain):
    top=max(((m+gain*d[mode-1],b) for b,m,d in rows),key=lambda z:(z[0],z[1].args),default=None)
    return top[1] if top and top[0]>.04 else a


class SequenceReserveBot(WinningOfferBot):
    def __init__(self,*args,offer,project):
        super().__init__(*args,offer=offer)
        self.project_mode,self.project_gain=project
        self.project_info=None
        self.project_turn=None

    def choose(self,v):
        locked=bool(self.cert_queue) or self.project_turn==v.turn
        a=super().choose(v)
        rows=options(self,v,a,locked)
        b=decision(a,rows,self.project_mode,self.project_gain)
        self.project_info=(a,b,rows) if rows else None
        if a!=b:self.project_turn=v.turn
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    m,g=c["sequence_reserve"]["mode"],c["sequence_reserve"]["gain"]
    if type(m) is not int or m not in (1,2) or type(g) not in (int,float) or not isfinite(g) or not 0<g<=10:
        raise ValueError("Invalid construction reserve")
    return SequenceReserveBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),project=(m,g))
