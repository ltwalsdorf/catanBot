"""A compact shared nonlinear critic over legal main-phase public successors."""
from dataclasses import replace
from functools import lru_cache
from math import isfinite,tanh
from board import EDGES,INCIDENT,TOUCHES,settlement_site_open
from planning_certified_finish import initial,advance,score
from planning_trade_defense import active_seat,payer_bundles
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import COSTS,bank_rate,covers,longest_road
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-graph-afterstate-v1"
KINDS=("road","settlement","city","buy","bank","end","confirm","cancel")
POINTS=("city","settlement")
WIDTH=7
FLAT=("turn","visible_points","rival_lead","delta_points","rival_road_award","army",
      "hand_size","near_discard","first_build_deficit","licensed_build","development_deficit",
      "loose_balance","production","missing_production","ore_grain","wood_brick","port_value",
      "longest_road","development_stock","own_development_cards","trade_net","rival_need_change")
GRAPH=("one_hop_site","two_hop_site","free_site_count","free_site_quality","threat_at_free_sites",
       "port_reach","specialized_reach","uncontested_paths","frontier_overlap","enemy_reach")
FEATURES=(*FLAT,*KINDS,*GRAPH)
DIM=len(FEATURES)

@lru_cache(maxsize=4096)
def dist(buildings,roads,seat):
    """Legal root-to-open-site distance with existing roads cost zero."""
    d={}
    for v,b in enumerate(buildings):
        if b and b[0]!=seat:continue
        if b==(seat,1) or b==(seat,2) or any(roads[e]==seat for e in INCIDENT[v]):d[v]=0
    for paid in (1,2):
        for v,n in tuple(d.items()):
            if n!=paid-1:continue
            if buildings[v] is not None and buildings[v][0]!=seat:continue
            for e in INCIDENT[v]:
                if roads[e] is not None:continue
                a,b=EDGES[e];q=b if a==v else a
                if q not in d and (buildings[q] is None or buildings[q][0]==seat):d[q]=paid
    return {v:n for v,n in d.items() if settlement_site_open(buildings,v)}

@lru_cache(maxsize=256)
def tile_features(board,block):
    out=[]
    special={p for a,b,r in board.ports if r is not None for p in (a,b)}
    ports={p for a,b,r in board.ports for p in (a,b)}
    for i,xs in enumerate(TOUCHES):
        pips=[0.]*5
        for t in xs:
            n=board.numbers[t]
            if n and t!=block:pips[board.resources[t]]+=(6-abs(7-n))/10
        out.append((tuple(pips),i in ports,i in special))
    return tuple(out)

@lru_cache(maxsize=3072)
def topology(board,block,buildings,roads,seat):
    roots=dist(buildings,roads,seat) if buildings.count((seat,1))<5 else {}
    rivals=[dist(buildings,roads,q) for q in range(4) if q!=seat and buildings.count((q,1))<5]
    tile=tile_features(board,block)
    def rival(v):return min((t.get(v,3) for t in rivals),default=3)
    def quality(v):return sum(tile[v][0])+.10*sum(n>0 for n in tile[v][0])
    def best(ls):return max(ls,default=0.)
    direct=tuple(v for v,d in roots.items() if not d)
    return (best(quality(v) for v,d in roots.items() if d==1),
            best(quality(v) for v,d in roots.items() if d==2),min(len(direct),7)/5,
            best(quality(v) for v in direct),
            sum(1/(1+rival(v)) for v in direct)/4,
            best(1/(1+d) for v,d in roots.items() if tile[v][1]),
            best(1/(1+d) for v,d in roots.items() if tile[v][2]),
            sum(rival(v)>d for v,d in roots.items() if d<=1)/8,
            sum(rival(v)<=d for v,d in roots.items() if d<=1)/8,
            min(16,max((sum(d<=1 for d in r.values()) for r in rivals),default=0))/10)

def after(v,root,a):
    if a.kind in ("end","cancel"):return root
    if a.kind=="buy":
        return replace(root,hand=change(root.hand,give=COSTS["buy"]),
                       bank=change(root.bank,take=COSTS["buy"]))
    if a.kind=="confirm":
        _,give,take=payer_bundles(v.offer,v.seat)
        return replace(root,hand=change(root.hand,give,take))
    return advance(root,v.seat,v.board,a)

@lru_cache(maxsize=4096)
def length(b,r,seat):
    return longest_road(b,r,seat)

def vector(v,root,a):
    s=v.seat;n=after(v,root,a);b,r,h=n.buildings,n.roads,n.hand
    rival=max(v.scores[q] for q in range(4) if q!=s)
    opp_need=0.
    if a.kind=="confirm":
        q,give,take=payer_bundles(v.offer,s)
        # Compare with the publicly confirmed minimum payment; do not invent
        # any additional rival resources or read the private counterparty hand.
        goals=[COSTS[k] for k,w in position_build_objectives(b,r,q) if k in POINTS and w>=4]
        opp_need=max((build_deficit(take,c)-build_deficit(give,c) for c in goals),default=0.)/3
    opts=[COSTS[k] for k,w in position_build_objectives(b,r,s) if k in POINTS and w>=4]
    rates=production(v.board,b,v.robber)[s]
    gap=min((build_deficit(h,c) for c in opts),default=6)
    flat=(v.turn/100,score(n,s)/9,rival/9,(score(n,s)-v.scores[s])/3,
          float(n.road_holder not in (None,s)),v.knights_played[s]/8,sum(h)/12,
          max(0.,sum(h)-7)/8,gap/5,float(gap==0),build_deficit(h,COSTS["buy"])/3,
          sum(min(q,3) for q in h)/10,sum(rates),sum(q==0 for q in rates)/5,
          min(rates[3:5]),min(rates[:2]),sum(q/bank_rate(v.board.ports,b,s,i) for i,q in enumerate(rates)),
          length(b,r,s)/12,(v.development_remaining-(a.kind=="buy"))/25,len(v.development)/8,
          (sum(h)-sum(root.hand))/5,opp_need)
    return (*flat,*(float(a.kind==k) for k in KINDS),*topology(v.board,v.robber,b,r,s))

def menu(bot,v,a,pending=False):
    if (pending or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or
        active_seat(v)!=v.seat or a.kind not in KINDS or not 19<=v.turn<=135 or
        not 3<=v.scores[v.seat]<=9):
        return (),()
    if v.offer is not None:
        if a.kind not in ("confirm","cancel") or not {b.kind for b in v.actions}.issuperset({"confirm","cancel"}):
            return (),()
        options=[(b,0.) for b in v.actions if b!=a and b.kind in ("confirm","cancel")]
    else:
        if a.kind in ("confirm","cancel"):return (),()
        ordinary=[b for b in v.actions if b.kind in KINDS and b!=a]
        if not ordinary:return (),()
        start=bot.score(v,a)
        if start>=100:return (),()
        groups={}
        for b in ordinary:
            if a.kind in POINTS and b.kind not in POINTS:continue
            y=bot.score(v,b)
            if y>=100:return (),()
            if y>=start-6.0:groups.setdefault(b.kind,[]).append((b,y-start))
        options=[item for group in groups.values() for item in sorted(group,key=lambda x:-x[1])[:2]]
    if not options:return (),()
    root=initial(v)
    return vector(v,root,a),tuple((b,vector(v,root,b),y) for b,y in options)

def configure(d):
    if not isinstance(d,dict) or set(d)!={"center","scale","hidden","bias","terminal","floor"}:
        raise ValueError("Invalid graph afterstate pack")
    def checked(xs,n):
        if not isinstance(xs,list) or len(xs)!=n or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>30 for x in xs):
            raise ValueError("Invalid graph afterstate dimension or coefficient")
        return tuple(xs)
    h=d["hidden"];f=d["floor"]
    if not isinstance(h,list) or len(h)!=WIDTH or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=1:
        raise ValueError("Invalid graph afterstate fit")
    s=checked(d["scale"],DIM)
    if min(s)<=0:raise ValueError("Scale must be positive")
    return checked(d["center"],DIM),s,tuple(checked(a,DIM) for a in h),checked(d["bias"],WIDTH),checked(d["terminal"],WIDTH),f

def value(cfg,x):
    c,s,W,B,V,_=cfg
    z=tuple((p-u)*v for p,u,v in zip(x,c,s))
    return sum(q*tanh(b+sum(a*v for a,v in zip(w,z))) for q,b,w in zip(V,B,W))

class GraphAfterstateBot(WinningOfferBot):
    def __init__(self,*args,offer,afterstate):
        super().__init__(*args,offer=offer)
        self.afterstate=afterstate
        self.shadow_off=False
        self.queries=0
        self.adjusted=0
        self.last_afterstate=()
        self.adjusted_turn=-1

    def choose(self,v):
        self.last_afterstate=()
        pending=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.shadow_off or self.adjusted_turn==v.turn or not any(self.afterstate[4]):return a
        x,alternates=menu(self,v,a,pending)
        if not alternates:return a
        self.queries+=1
        anchor=value(self.afterstate,x)
        ranked=[(value(self.afterstate,y)-anchor+.011*min(0,gap),b) for b,y,gap in alternates]
        gain,b=max(ranked,key=lambda t:t[0])
        if gain<=self.afterstate[-1]:return a
        self.adjusted+=1
        self.adjusted_turn=v.turn
        self.last_afterstate=(a,b,gain)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return GraphAfterstateBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),afterstate=configure(cfg["graph_afterstate"]))
