"""Compare exact deterministic public successors with a shared outcome value."""
from dataclasses import replace
from functools import lru_cache
from math import isfinite
from planning_build_pair import roll_outcomes
from planning_certified_finish import initial,advance,score
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import COSTS,bank_rate,longest_road
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-successor-value-v1"
KINDS=("city","settlement","road","bank","buy","end")
STATIC=("points","next_funded_point","next_point_in_expectation","next_funded_buy",
        "weighted_deficit","output","output_balance","wheat_ore_balance",
        "port_throughput","breadth","owned_road_length","road_award","hand_value",
        "hand_draw_hazard","depleted_piece","purchase","elapsed","released_rival_award")
FEATURES=(*STATIC,*(k for k in KINDS),*("early:"+k for k in STATIC[:12]),
          *("pressured:"+k for k in STATIC[:12]))

def configure(c):
    if not isinstance(c,dict) or set(c)!={"weights","floor","scope"}:
        raise ValueError("Invalid successor model")
    w,f,s=(c[k] for k in ("weights","floor","scope"))
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(
        type(x) not in (float,int) or not isfinite(x) or abs(x)>12 for x in w)
        or type(f) not in (float,int) or not isfinite(f) or not 0<=f<=.5
        or s not in ("all","no-build-delay","positive")):
        raise ValueError("Invalid successor coefficients")
    return tuple(w),f,s

def eligible(b,v,a,queued=False):
    return (not queued and not b.last_certificate and not b.last_winning_quote and
            v.phase=="main" and v.offer is None and a.kind in KINDS and
            v.scores[v.seat]<8 and max(v.scores)<9 and sum(v.hand)>=3)

@lru_cache(maxsize=8192)
def road_length(buildings,roads,seat):
    return longest_road(buildings,roads,seat)

def successor(root,v,a):
    if a.kind=="end":return root
    if a.kind=="buy":
        # Payment and stock are deterministic; do not peek at the drawn card.
        return replace(root,hand=change(root.hand,give=COSTS["buy"]),
                       bank=change(root.bank,take=COSTS["buy"]))
    return advance(root,v.seat,v.board,a)

def vector(v,root,a):
    s=v.seat
    nxt=successor(root,v,a)
    b,r,h=nxt.buildings,nxt.roads,nxt.hand
    opts=position_build_objectives(b,r,s)
    point=[COSTS[k] for k,w in opts if k in ("city","settlement") and w>=4]
    buy=v.development_remaining>int(a.kind=="buy")
    buy_cost=COSTS["buy"]
    reserves=tuple(bank_rate(v.board.ports,b,s,i) for i in range(5))
    own,risk=0.,0.
    can,dev,potential=0.,0.,0.
    def parts(available,p):
        gap=min((build_deficit(available,g) for g in point),default=6)
        return p*(gap==0),p*((1+gap)**-1),p*(buy and not build_deficit(available,buy_cost))
    # Frozen-board one-roll forecast: a seven contributes zero receipts here.
    # Separately expose the seven hazard; do not imply future board determinism.
    for mass,delta,_ in (*roll_outcomes(v.board,b,v.robber,s,nxt.bank),(6,(0,)*5,None)):
        p=mass/36
        new=tuple(x+y for x,y in zip(h,delta))
        x,y,z=parts(new,p)
        can+=x;potential+=y;dev+=z
        risk+=p*max(0,sum(new)//2)*(sum(new)>7)/6
    prod=production(v.board,b,v.robber)[s]
    liq=sum(t/(1+1.6*i) for t,i in zip(h,prod))/8
    gain=score(nxt,s)-v.scores[s]
    road=road_length(b,r,s)
    port=sum(q/n for q,n in zip(prod,reserves))
    goal=min((build_deficit(h,c) for c in point),default=6)
    basics=(gain,can,potential,dev,1/(1+goal),sum(prod),
        sum(min(.32,p) for p in prod),min(prod[3],prod[4]),port,len(point)/2,
        road/10,float(nxt.road_holder==s),liq,risk,
        float(b.count((s,1))>=5)+float(r.count(s)>=15),float(a.kind=="buy"),
        float(a.kind=="end"),float(root.road_holder not in (s,None) and nxt.road_holder!=root.road_holder))
    early=max(0.,1-v.turn/78)
    pressure=max(0.,(max(v.scores)-4)/5)
    return (*basics,*(float(a.kind==k) for k in KINDS),
            *(early*x for x in basics[:12]),*(pressure*x for x in basics[:12]))

def menu(bot,v,anchor):
    road_lengths=None
    if any(a.kind=="road" for a in v.actions):
        road_lengths=tuple(road_length(v.buildings,v.roads,i) for i in range(4))
    start=bot.score(v,anchor,road_lengths)
    if start>=100:return ()
    groups={}
    for action in v.actions:
        if action.kind not in KINDS or action==anchor:continue
        s=bot.score(v,action,road_lengths)
        if s>=100:return ()
        if s<start-12.3:continue
        groups.setdefault(action.kind,[]).append((s,action))
    variants=[]
    for k,rows in groups.items():
        for s,a in sorted(rows,key=lambda x:-x[0])[:2 if k in ("road","bank","city","settlement") else 1]:
            variants.append((a,s))
    if not variants:return ()
    root=initial(v)
    x=vector(v,root,anchor)
    return tuple((a,tuple(b-d for b,d in zip(vector(v,root,a),x)),s-start) for a,s in variants)

class SuccessorBot(WinningOfferBot):
    def __init__(self,*args,offer,successor_value):
        super().__init__(*args,offer=offer)
        self.successor_value=successor_value
        self.last_successor=()
        self.exposed=0
        self.changed_at=-1

    def choose(self,v):
        self.last_successor=()
        queued=bool(self.cert_queue)
        a=super().choose(v)
        if self.changed_at==v.turn or not eligible(self,v,a,queued):
            return a
        w,f,scope=self.successor_value
        rows=menu(self,v,a)
        if not rows:return a
        self.exposed+=1
        def permitted(b,x):
            if scope=="no-build-delay" and a.kind in ("city","settlement") and b.kind not in ("city","settlement"):
                return False
            if scope=="positive" and (b.kind=="end" or x[0]<0 or (x[0]==0 and x[2]<-.2)):
                return False
            return True
        ranked=[(sum(p*q for p,q in zip(w,x)),g,b) for b,x,g in rows if permitted(b,x)]
        best=max(ranked,key=lambda t:t[:2],default=None)
        if not best or best[0]<=f:return a
        edge,_,b=best
        self.changed_at=v.turn
        self.last_successor=(a,b,edge)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return SuccessorBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),successor_value=configure(cfg["successor_value"]))
