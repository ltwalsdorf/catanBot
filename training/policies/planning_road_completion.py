"""Learn which paid road choices actually become settlements."""
from math import isfinite
from functools import lru_cache
from board import NEIGHBORS
from simulator import COSTS,longest_road
from planning_road_frontier import reachable,append_edge
from planning_site_portfolio import site_pips
from planning_v2 import production
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-road-completion-v1"
FEATURES=("legacy_margin","direct_sites","second_road_sites","best_quality","best_scarce",
          "best_direct_quality","best_completion","protected_direct","port","network_length",
          "early_completion","goal_deficit","pressure_cuts","independent_direct")

@lru_cache(maxsize=8192)
def length(b,r,p):
    return longest_road(b,r,p)

def menu(bot,v,a,protected=False):
    if (protected or bot.last_certificate or bot.last_winning_quote or a.kind!="road" or
        v.phase!="main" or v.offer is not None or active_seat(v)!=v.seat or
        not 3<=v.scores[v.seat]<=8 or max(v.scores)>=9 or not 8<=v.turn<=120):
        return ()
    p=v.seat;b=v.buildings;r=v.roads
    other=[x for x in v.actions if x.kind=="road" and x!=a]
    if not other:return ()
    baseline=bot.score(v,a)
    if baseline>=100:return ()
    options=[(x,bot.score(v,x)) for x in other]
    options=sorted(((x,z) for x,z in options if baseline-4.1<=z<100),
                   key=lambda x:(-x[1],x[0].args))[:7]
    if not options:return ()
    before=dict(reachable(b,r,p,1))
    risks={k:dict(reachable(b,r,k,1)) for k in range(4) if p!=k}
    rates=production(v.board,b,v.robber)[p]
    pips=site_pips(v.board)
    post=tuple(n-c for n,c in zip(v.hand,COSTS["road"]))
    ports={z for a,b,_ in v.board.ports for z in (a,b)}
    # o[v] is the minimum number of further paid edges needed. Only record
    # sites whose distance the chosen edge actually reduced.
    def assess(x,rank):
        newer=append_edge(r,x.args[0],p)
        prospects=[]
        for site,dist in reachable(b,newer,p,1):
            if dist>=before.get(site,2):continue
            pip=pips[site]
            quality=sum(pip)/12.
            scarcity=sum(n/(1+5*y) for n,y in zip(pip,rates))/12.
            pressure=max((1/(1+d) for k,t in risks.items() for q in (site,*NEIGHBORS[site])
                          if (d:=t.get(q)) is not None),default=0.)
            gaps=tuple(max(0,c+dist*z-h) for c,z,h in zip(COSTS["settlement"],COSTS["road"],post))
            # Limited production mitigates a gap but never counts as cards in
            # hand. Settlement path value is learned from actual constructions.
            burden=sum(g/(.65+1.5*y) for g,y in zip(gaps,rates))
            readiness=1/(1+burden+dist+.85*pressure)
            prospects.append((site,dist,quality,scarcity,pressure,burden,readiness))
        direct=[q for q in prospects if q[1]==0]
        def peak(f,ls=prospects):return max(map(f,ls),default=0.)
        completion=peak(lambda q:q[2]*q[6])
        threatened=sum(q[4] for q in direct)
        pair=any(t[0] not in NEIGHBORS[q[0]] for i,q in enumerate(direct) for t in direct[i+1:])
        vector=(rank/4.,len(direct)/3.,(len(prospects)-len(direct))/4.,
                peak(lambda q:q[2]/(1+q[1])),peak(lambda q:q[3]/(1+q[1])),
                peak(lambda q:q[2],direct),completion,peak(lambda q:1-q[4],direct),
                peak(lambda q:float(q[0] in ports)/(1+q[1])),length(b,newer,p)/8,
                completion*max(0.,1-v.turn/90),peak(lambda q:1/(1+q[5])),
                threatened/3.,float(pair))
        return vector,tuple(q[0] for q in prospects)
    xa,sa=assess(a,baseline)
    out=[]
    for y,rank in options:
        xb,sb=assess(y,rank)
        # Ignore moves with no settlement follow-through on either arm, and
        # geometrically equivalent branches with the same project and length.
        if (not (sa or sb) or (sa==sb and xa[1:]==xb[1:])):continue
        d=tuple(u-w for u,w in zip(xb,xa))
        out.append((y,d,sa,sb))
    return tuple(out)

def configure(data):
    if not isinstance(data,dict) or set(data)!={"weights","floor"}:
        raise ValueError("Invalid road completion settings")
    w,f=data["weights"],data["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float)
       or not isfinite(x) or abs(x)>16 for x in w) or type(f) not in (int,float)
       or not isfinite(f) or not 0<=f<=1):
        raise ValueError("Invalid road completion coefficients")
    return tuple(w),f

class RoadCompletionBot(WinningOfferBot):
    def __init__(self,*args,offer,completion):
        super().__init__(*args,offer=offer)
        self.completion=completion
        self.last_completion=()
        self.shadow_off=False
        self.shadow_calls=0
        self.changed_values=0

    def choose(self,v):
        self.last_completion=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.shadow_off:return a
        rows=menu(self,v,a,protected)
        if not rows:return a
        self.shadow_calls+=1
        w,f=self.completion
        def label(row):return sum(k*t for k,t in zip(w,row[1]))
        x=max(rows,key=label)
        value=label(x)
        if value<=f:return a
        self.changed_values+=1
        self.last_completion=(a,x[0],value,x[2],x[3])
        return x[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RoadCompletionBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),completion=configure(cfg["road_completion"]))
