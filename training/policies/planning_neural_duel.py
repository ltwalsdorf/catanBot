"""A small shared neural utility for legal main-phase decisions."""
from dataclasses import replace
from math import isfinite,tanh
from functools import lru_cache
from board import TOUCHES,TILES
from planning_certified_finish import initial,advance,score
from planning_road_frontier import reachable
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from resource_tracker import change
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-neural-duel-v1"
KINDS=("city","settlement","road","bank","buy","end","plenty","monopoly","knight","roads")
STATIC=("legacy","age","score","leader","hand","post_hand","point_delta",
        "point_gap","deck_gap","production","production_gain","coverage","port_liquidity",
        "next_sites","open_sites","knight_award","robber_recovery","mature_cards","hold_risk",
        "resource_marginal","paid_road")
FEATURES=(*STATIC,*KINDS)
WIDTH=10

def allowed(bot,v,a,queued=False):
    return (not queued and not bot.last_certificate and not bot.last_winning_quote and
            v.phase=="main" and v.offer is None and active_seat(v)==v.seat and
            a.kind in KINDS and 3<=v.scores[v.seat]<8 and max(v.scores)<9)

def vector(bot,v,root,a,prior):
    p=v.seat
    k=a.kind
    if k in ("buy","end","knight","roads"):
        h=change(root.hand,give=COSTS["buy"]) if k=="buy" else root.hand
        nxt=replace(root,hand=h)
    else:
        nxt=advance(root,p,v.board,a)
    h=nxt.hand
    b,r=nxt.buildings,nxt.roads
    prod=production(v.board,b,v.robber)[p]
    before=production(v.board,v.buildings,v.robber)[p]
    goals=position_build_objectives(b,r,p)
    pg=min((build_deficit(h,COSTS[x]) for x,w in goals if x in ("city","settlement") and w>=4),default=6)
    bg=build_deficit(h,COSTS["buy"]) if v.development_remaining>int(k=="buy") else 6
    rate=tuple(bank_rate(v.board.ports,b,p,i) for i in range(5))
    sites=reachable(b,r,p,min(2,15-r.count(p)) if k=="roads" else 1)
    army=bot.award_progress(v,v.knights_played,v.knights_played[p]+1,3,v.army_award) if k=="knight" else 0.
    robber=0.
    if k=="knight" and v.board.numbers[v.robber]:
        pip=6-abs(7-v.board.numbers[v.robber])
        robber=min(1.,sum(x[1] for t in TILES[v.robber] if (x:=b[t]) is not None and x[0]==p)*pip/12)
    impact=sum((x-y)/(1+4*z) for x,y,z in zip(h,root.hand,before))/6.
    basic=(max(-2.,min(2.,prior/10.)),min(v.turn/100.,1.5),v.scores[p]/10.,max(v.scores)/10.,
           min(sum(root.hand),18)/18.,min(sum(h),18)/18.,(score(nxt,p)-v.scores[p])/2.,
           1/(1+pg),1/(1+bg),min(sum(prod),2.4)/2.4,
           max(-.6,min(.6,(sum(prod)-sum(before))*2)),
           sum(min(.26,x) for x in prod)/1.3,sum(min(4,n)/r for n,r in zip(h,rate))/5,
           min(8,len(sites))/8.,min(4,sum(d==0 for _,d in sites))/4.,
           min(1.,army/5),robber,
           min(4,sum(t<v.turn and x!="point" for x,t in v.development))/4.,
           max(0.,min(1.,(sum(h)-7)/8.)),max(-1.,min(1.,impact)),float(k=="road"))
    return (*basic,*(float(k==u) for u in KINDS))

def feature_menu(bot,v,a):
    start=bot.score(v,a)
    if start>=100:return ()
    groups={}
    for b in v.actions:
        if b==a or b.kind not in KINDS:continue
        z=bot.score(v,b)
        if z>=100:return ()
        if z<start-14:continue
        groups.setdefault(b.kind,[]).append((b,z))
    shortlist=[row for k,group in groups.items()
         for row in sorted(group,key=lambda x:(-x[1],x[0].args))[:2 if k==a.kind else 1]]
    if not shortlist:return ()
    root=initial(v)
    anchor=vector(bot,v,root,a,start)
    return anchor,tuple((b,vector(bot,v,root,b,z),z-start) for b,z in shortlist)

def configure(d):
    if not isinstance(d,dict) or set(d)!={"w","b","u","floor","scope"}:
        raise ValueError("Invalid neural-duel checkpoint")
    w,b,u,f,s=(d[k] for k in ("w","b","u","floor","scope"))
    def vec(x,n):
        return isinstance(x,list) and len(x)==n and all(type(k) in (int,float) and isfinite(k) and abs(k)<=16 for k in x)
    if (not isinstance(w,list) or len(w)!=WIDTH or not all(vec(x,len(FEATURES)) for x in w)
        or not vec(b,WIDTH) or not vec(u,WIDTH) or type(f) not in (int,float) or not isfinite(f)
        or not 0<=f<=1 or s not in ("all","safe","same")):
        raise ValueError("Invalid neural-duel coefficients")
    return tuple(map(tuple,w)),tuple(b),tuple(u),f,s

def utility(net,x):
    w,b,u,*_=net
    return sum(d*tanh(c+sum(a*t for a,t in zip(row,x))) for row,c,d in zip(w,b,u))

def permitted(mode,a_kind,b_kind):
    if mode=="same":return a_kind==b_kind
    if mode=="safe":return a_kind not in ("city","settlement") or b_kind in ("city","settlement")
    return True

class NeuralDuelBot(WinningOfferBot):
    def __init__(self,*args,offer,duel):
        super().__init__(*args,offer=offer)
        self.duel=duel
        self.shadow_off=False
        self.shadow_calls=0
        self.changed_values=0
        self.changed_turn=-1
        self.last_duel=()

    def choose(self,v):
        self.last_duel=()
        queued=bool(self.cert_queue)
        a=super().choose(v)
        if self.shadow_off or self.changed_turn==v.turn or not allowed(self,v,a,queued):return a
        rows=feature_menu(self,v,a)
        if not rows:return a
        self.shadow_calls+=1
        before,options=rows
        base=utility(self.duel,before)
        floor,mode=self.duel[3:]
        rank=[(utility(self.duel,x)-base,g,b) for b,x,g in options if permitted(mode,a.kind,b.kind)]
        best=max(rank,key=lambda t:t[:2],default=None)
        if best is None or best[0]<=floor:return a
        self.changed_values+=1
        self.changed_turn=v.turn
        self.last_duel=(a,best[2],best[0])
        return best[2]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return NeuralDuelBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
       read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
       read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
       offer=read_offer(cfg["winning_offer"]),duel=configure(cfg["neural_duel"]))
