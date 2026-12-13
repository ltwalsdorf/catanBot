"""Rank close main moves by which public expansion opportunities they can fund."""
from functools import lru_cache
from math import isfinite
from board import EDGES,INCIDENT,NEIGHBORS,TOUCHES,settlement_site_open
from simulator import COSTS,available_road_sites,bank_rate
from planning_v2 import production
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer

KINDS=("road","settlement","city","bank","end")
FEATURES=("base",*KINDS,"cards","wood","brick","wool","wheat","ore","settlement_missing",
    "city_missing","funded_direct","best_direct","best_one_road","strongest_port","contest_funded",
    "contest_one_road","public_production","city_yield","claim_strength","settlement_space","discard_exposure")
GOALS=(COSTS["settlement"],tuple(a+b for a,b in zip(COSTS["road"],COSTS["settlement"])))

@lru_cache(maxsize=4096)
def routes(buildings,roads,seat):
    direct=set()
    follow=set()
    for q,es in enumerate(INCIDENT):
        if settlement_site_open(buildings,q) and any(roads[e]==seat for e in es):
            direct.add(q)
    for e in available_road_sites(buildings,roads,seat):
        follow.update(q for q in EDGES[e] if q not in direct and settlement_site_open(buildings,q))
    return frozenset(direct),frozenset(follow)

def projected(v,a):
    """Apply only a presently legal action; no future dice or opponent cards."""
    b,r,h,bank=list(v.buildings),list(v.roads),list(v.hand),list(v.bank)
    if a.kind=="bank":
        i,j=a.args
        rate=bank_rate(v.board.ports,b,v.seat,i)
        h[i]-=rate; h[j]+=1
        bank[i]+=rate; bank[j]-=1
    elif a.kind in COSTS:
        q,=a.args
        if a.kind=="road":r[q]=v.seat
        else:b[q]=(v.seat,1 if a.kind=="settlement" else 2)
        for i,num in enumerate(COSTS[a.kind]):h[i]-=num;bank[i]+=num
    return tuple(b),tuple(r),tuple(h),tuple(bank)

def missing(v,b,h,stock,cost):
    # One conservative round of maritime conversion of genuinely surplus stock.
    short=sum(max(0,n-h[i]) for i,n in enumerate(cost))
    demand=sum(min(stock[i],max(0,n-h[i])) for i,n in enumerate(cost))
    swaps=sum(max(0,num-cost[i])//bank_rate(v.board.ports,b,v.seat,i) for i,num in enumerate(h))
    return short-min(swaps,demand)

def claim_probability(bot,view,rival):
    if view.hand_sizes[rival]<3:
        return 0.
    total=ready=near=0.
    for h,p in bot.beliefs(rival).items():
        total+=p
        deficit=sum(max(0,c-n) for c,n in zip(COSTS["settlement"],h))
        ready+=p*(deficit==0)
        near+=p*(deficit==1)
    if not total:
        return 0.
    distance=(rival-view.seat)%4
    return ((ready+.28*near)/total)*(1.0 if distance==1 else .70 if distance==2 else .49)


def opportunities(bot,v,anchor,limit):
    if (v.phase!="main" or anchor.kind not in KINDS or v.offer is not None or v.scores[v.seat]>7 or
        v.turn>75 or getattr(bot,"last_certificate",()) or getattr(bot,"last_winning_quote",()) or
        getattr(bot,"cert_queue",())):
        return ()
    seat=v.seat
    raw=bot.score(v,anchor)
    if raw>=100:return ()
    choices=sorted(((bot.score(v,a)-raw,a) for a in v.actions if a.kind in KINDS and a!=anchor),
                   key=lambda x:x[0],reverse=True)
    choices=[(gap,a) for gap,a in choices if gap>=-limit and raw+gap<100][:7]
    if not choices:return ()
    threats={}
    for p in range(4):
        if p==seat or v.buildings.count((p,1))>=5:continue
        for q in routes(v.buildings,v.roads,p)[0]:
            chance=threats.setdefault(q,[])
            chance.append(p)
    if not threats:return ()
    ports={q:p for u,w,p in v.board.ports for q in (u,w)}
    rates=production(v.board,v.buildings,v.robber)[seat]
    risk={}
    def value(q):
        y=sum((6-abs(7-v.board.numbers[t]))/36 for t in TOUCHES[q] if v.board.numbers[t])
        p=.0 if q not in ports else .28+(.18 if ports[q] is None else min(.35,rates[ports[q]]))
        return y,p
    def danger(q):
        rivals={k for i in (q,*NEIGHBORS[q]) for k in threats.get(i,())}
        for k in rivals:
            if k not in risk:risk[k]=claim_probability(bot,v,k)
        return min(1.,sum(.16+.84*risk[k] for k in rivals))
    def vector(gap,a):
        b,r,h,stock=projected(v,a)
        ds,fs=routes(b,r,seat)
        if b.count((seat,1))>=5: ds=fs=frozenset()
        ms,mr=(missing(v,b,h,stock,c) for c in GOALS)
        mc=missing(v,b,h,stock,COSTS["city"])
        d0,f0=1/(1+ms),1/(2+mr)
        contested={q for q in ds|fs if any(i in threats for i in (q,*NEIGHBORS[q]))}
        cq=a.args[0] if a.kind=="settlement" else None
        if cq is not None and any(i in threats for i in (cq,*NEIGHBORS[cq])):contested.add(cq)
        cy=sum(value(a.args[0])) if a.kind in ("city","settlement") else 0.
        post=sum(production(v.board,b,v.robber)[seat])
        x=(gap/3,*(float(a.kind==k) for k in KINDS),sum(h)/10,*(n/4 for n in h),ms/4,mc/5,
            min(4,len(ds))*float(ms==0)/4,max((sum(value(q))*d0 for q in ds),default=0.),
            max((sum(value(q))*f0 for q in fs),default=0.),
            max((value(q)[1]*(d0 if q in ds else f0) for q in ds|fs),default=0.),
            max((danger(q)*sum(value(q))*d0 for q in contested&ds),default=0.),
            max((danger(q)*sum(value(q))*f0 for q in contested&fs),default=0.),
            post/3,cy,(danger(cq)*sum(value(cq))) if cq in contested else 0.,
            (5-b.count((seat,1)))/5,max(0,sum(h)-7)/6)
        return x,contested
    x0,t0=vector(0,anchor)
    rows=[]
    for gap,a in choices:
        x,t=vector(gap,a)
        union=t|t0
        if not union or (a.kind!="settlement" and anchor.kind!="settlement" and x[13:19]==x0[13:19]):continue
        rows.append((a,tuple(u-w for u,w in zip(x,x0)),gap,tuple(sorted(union))))
    return tuple(rows)

def read_reserve(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"early_weights","win_weights","mix","floor","close","stage"}:
        raise ValueError("Invalid expansion reserve checkpoint")
    def vector(key):
        w=cfg[key]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>25 for x in w):
            raise ValueError("Invalid expansion coefficients")
        return tuple(w)
    m,f,h,s=(cfg[k] for k in ("mix","floor","close","stage"))
    if any(type(x) not in (int,float) or not isfinite(x) for x in (m,f,h)) or not 0<=m<=1 or not 0<=f<=.5 or not .3<=h<=3.3 or s not in ("all","construct","reserve"):
        raise ValueError("Invalid expansion reserve limits")
    return vector("early_weights"),vector("win_weights"),m,f,h,s

class ExpansionReserveBot(WinningOfferBot):
    def __init__(self,*args,offer,expansion_reserve):
        super().__init__(*args,offer=offer)
        e,w,m,self.reserve_floor,self.reserve_close,self.reserve_stage=expansion_reserve
        self.reserve_w=tuple(m*x+(1-m)*y for x,y in zip(e,w))
        self.reserve_turn=None
        self.last_reserve_override=()

    def choose(self,v):
        self.last_reserve_override=()
        a=super().choose(v)
        if self.reserve_turn==v.turn:return a
        rows=opportunities(self,v,a,self.reserve_close)
        ranked=[(sum(u*t for u,t in zip(self.reserve_w,x)),gap,b,t)
                for b,x,gap,t in rows if self.reserve_stage=="all" or
                (self.reserve_stage=="construct" and b.kind in ("road","settlement")) or
                (self.reserve_stage=="reserve" and a.kind in ("city","road","bank") and b.kind in ("end","settlement","bank"))]
        if not ranked:return a
        score,gap,b,t=max(ranked,key=lambda row:row[:2])
        if score<=self.reserve_floor:return a
        self.reserve_turn=v.turn
        self.last_reserve_override=(a,b,score,gap,t)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-expansion-reserve-v1":return older(seed,seat,cfg)
    return ExpansionReserveBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),expansion_reserve=read_reserve(cfg["expansion_reserve"]))
