"""Treat reachable expansion sites as a portfolio, not independent points."""
from functools import lru_cache
from math import isfinite
from board import NEIGHBORS,TOUCHES
from planning_road_frontier import reachable, append_edge
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-site-portfolio-v1"
FEATURES=("viable_best","independent_second","rival_only_outlet","scarce_inputs")
KEYS=("quality","second","denial","scarcity","scope","margin")

def configure(d):
    if not isinstance(d,dict) or set(d)!=set(KEYS):
        raise ValueError("Invalid site portfolio fields")
    v=tuple(d[k] for k in KEYS)
    if (v[4] not in ("both","settlement","road") or any(
            type(x) not in (int,float) or not isfinite(x) or not 0<=x<=9
            for x in (*v[:4],v[5]))):
        raise ValueError("Invalid site portfolio profile")
    return v

@lru_cache(maxsize=8192)
def site_pips(board):
    return tuple(tuple(sum(6-abs(7-board.numbers[t]) for t in ts
                           if board.resources[t]==r and board.numbers[t]>0)
                       for r in range(5)) for ts in TOUCHES)

def portfolio(rows):
    """Best single opening and bonus from the best compatible pair."""
    if not rows:return 0.,0.
    best=max(w for _,w in rows)
    pair=max((a+b for i,(u,a) in enumerate(rows) for v,b in rows[i+1:]
              if v not in NEIGHBORS[u]),default=0.)
    return best,max(0.,pair-best)

def values(v,choices,scarcity):
    p=v.seat
    b0,r0=v.buildings,v.roads
    rates=production(v.board,b0,v.robber)
    pips=site_pips(v.board)
    ports={z:k for a,b,k in v.board.ports for z in (a,b)}
    def quality(site,seat,rate):
        x=pips[site]
        # Value a resource more when existing production is scarce; do not
        # discard raw pips. A generic port earns credit only with some supply.
        bonus=sum(n/(1+5*y) for n,y in zip(x,rate))/12
        port=0.
        if site in ports:
            r=ports[site]
            port=.11+.20*(max(rate) if r is None else rate[r]+x[r]/36.)
        return sum(x)/12+scarcity*bonus+port
    remaining={s:reachable(b0,r0,s,1) for s in range(4) if s!=p}
    lossbase={s:max((quality(z,s,rates[s])*(1. if d==0 else .41)
                    for z,d in sites),default=0.) for s,sites in remaining.items()}
    for a in choices:
        z=a.args[0]
        b,r=b0,r0
        post=rates[p]
        if a.kind=="settlement":
            b=b0[:z]+((p,1),)+b0[z+1:]
            post=tuple(x+y/36 for x,y in zip(post,pips[z]))
        else:
            r=append_edge(r0,z,p)
        frontier=reachable(b,r,p,1)
        best,second=portfolio([(t,quality(t,p,post)*(1. if d==0 else .41)) for t,d in frontier])
        if a.kind=="settlement":
            best+=quality(z,p,rates[p])
        denial=0.
        for s,sites in remaining.items():
            if not sites or not lossbase[s]:continue
            newer=reachable(b,r,s,1)
            if newer==sites:continue
            slot=max((quality(t,s,rates[s])*(1. if d==0 else .41) for t,d in newer),default=0.)
            denial+=max(0.,lossbase[s]-slot)*(.45+.06*v.scores[s])
        yield a,best,second,denial,len(frontier)

class SitePortfolioBot(WinningOfferBot):
    def __init__(self,*args,offer,site_portfolio):
        super().__init__(*args,offer=offer)
        self.site_portfolio=site_portfolio
        self.shadow_off=False
        self.shadow_calls=0
        self.changed_values=0
        self.last_portfolio=()

    def choose(self,v):
        self.last_portfolio=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if (self.shadow_off or protected or self.last_certificate or self.last_winning_quote or
                a.kind not in ("road","settlement") or v.phase!="main" or v.offer is not None
                or active_seat(v)!=v.seat or not 3<=v.scores[v.seat]<=8 or max(v.scores)>=9):
            return a
        q,s,d,c,scope,margin=self.site_portfolio
        if scope!="both" and a.kind!=scope:return a
        others=[x for x in v.actions if x.kind==a.kind and x!=a]
        if not others:return a
        prior=self.score(v,a)
        if prior>=100:return a
        scores={x:self.score(v,x) for x in others}
        close=[x for x in others if prior-4<=scores[x]<100]
        if not close:return a
        self.shadow_calls+=1
        scores[a]=prior
        rows=list(values(v,[a,*close],c))
        def rank(row):
            x,one,two,cut,_=row
            return scores[x]+q*one+s*two+d*cut
        b=max(rows,key=rank)
        edge=rank(b)-rank(rows[0])
        if edge<=margin:return a
        self.changed_values+=1
        self.last_portfolio=(a,b[0],edge,rows[0][1:],b[1:])
        return b[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return SitePortfolioBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),site_portfolio=configure(cfg["site_portfolio"]))
