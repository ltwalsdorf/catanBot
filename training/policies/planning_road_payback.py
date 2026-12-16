"""Price the opportunity cost of committing scarce timber and brick now."""
from functools import lru_cache
from math import isfinite
from board import NEIGHBORS
from planning_road_frontier import reachable,append_edge
from planning_site_portfolio import site_pips
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,longest_road,bank_rate
from weighted_bot import build_deficit

ARCH="planning-road-payback-v1"
KINDS=("end","buy","bank")
FEATURES=("legacy_gap","turn","points","hand","spare_wood","spare_brick","wool_grain",
          "road_supply","road_input_rate","buy_supply","own_production","road_length",
          "award_remaining","own_award","own_existing_front","road_front_count","road_best_direct",
          "road_best_delayed","road_best_fundability","rival_can_claim","cuts_rival_path",
          "best_port","same_turn_build","road_award_now","alt_end","alt_buy","alt_bank",
          "alt_goal_gain","retains_road_inputs","discounted_port_credit")

@lru_cache(maxsize=4096)
def length(b,r,p):
    return longest_road(b,r,p)

def menu(bot,v,a,protected=False):
    if (protected or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or
        v.offer is not None or active_seat(v)!=v.seat or a.kind!="road" or
        not 7<=v.turn<=120 or v.scores[v.seat]>=8 or max(v.scores)>=9):
        return ()
    p=v.seat; b=v.buildings; r=v.roads; h=v.hand
    if any(x.kind in ("settlement","city") for x in v.actions):return ()
    old_score=bot.score(v,a)
    if old_score>=100:return ()
    alternatives={}
    for x in v.actions:
        if x.kind not in KINDS:continue
        value=bot.score(v,x)
        if value>=100:return ()
        if x.kind not in alternatives or value>alternatives[x.kind][1]:
            alternatives[x.kind]=(x,value)
    alternatives={k:(x,v) for k,(x,v) in alternatives.items() if v>=old_score-7.}
    if not alternatives:return ()
    road=r[:a.args[0]]+(p,)+r[a.args[0]+1:]
    before=dict(reachable(b,r,p,1))
    afterward=dict(reachable(b,road,p,1))
    new=[(s,d) for s,d in afterward.items() if d<before.get(s,2)]
    others=tuple(k for k in range(4) if k!=p)
    rival=[dict(reachable(b,r,k,1)) for k in others]
    projected_rival=[dict(reachable(b,road,k,1)) for k in others]
    cuts=sum(sum(max(0,t.get(s,2)-d) for s,d in q.items()) for q,t in zip(rival,projected_rival))
    rates=production(v.board,b,v.robber)[p]
    pips=site_pips(v.board)
    post=tuple(x-y for x,y in zip(h,COSTS["road"]))
    def threat(s):
        return max((1/(1+q[u]) for q in rival for u in (s,*NEIGHBORS[s]) if u in q),default=0.)
    def quality(s):
        return (sum(pips[s])+sum(x>0 and rates[i]<.10 for i,x in enumerate(pips[s])))/12.
    def burden(s,d):
        need=[max(0,c+d*z-w) for c,z,w in zip(COSTS["settlement"],COSTS["road"],post)]
        return quality(s)/(1+d+.75*threat(s)+sum(g/(.72+2*y) for g,y in zip(need,rates)))
    best=max((burden(s,d) for s,d in new),default=0.)
    port_sites={s0 for u,w,q in v.board.ports for s0 in (u,w)
                if not any(b[z] and b[z][0]==p for z in (u,w))}
    prior_len=length(b,r,p); new_len=length(b,road,p)
    rival_len=max(length(b,r,q) for q in others)
    target=max(5,rival_len+(v.road_award!=p))
    award=new_len>=target and v.road_award!=p
    if award:return ()
    direct=any(d==0 for s,d in afterward.items()) and b.count((p,1))<5
    recipe=tuple(COSTS[k] for k in ("city","settlement","buy") if
                (k!="settlement" or direct) and (k!="buy" or v.development_remaining) and
                (k!="city" or (b.count((p,1))>0 and b.count((p,2))<4)))
    def ready(hand):
        return max((1/(1+build_deficit(hand,c)) for c in recipe),default=0.)
    shared=(v.turn/80,v.scores[p]/8,sum(h)/10,max(0,h[0]-1)/4,max(0,h[1]-1)/4,
            min(h[2],h[3])/3,(15-r.count(p))/15,min(rates[:2]),min(rates[2:]),
            sum(rates),prior_len/9,max(0,target-new_len)/6,float(v.road_award==p),
            max((quality(s) for s,d in before.items() if d==0),default=0.),len(new)/5.,
            max((quality(s) for s,d in new if d==0),default=0.),
            max((quality(s) for s,d in new if d==1),default=0.),best,
            max((threat(s) for s,d in new),default=0.),cuts/4,
            max((quality(s)/(1+d) for s,d in new if s in port_sites),default=0.),
            float(direct and build_deficit(post,COSTS["settlement"])==0),float(award))
    out=[]
    for k,(a1,score) in alternatives.items():
        hh=list(h)
        credit=0.
        if k=="bank":
            sell,buy=a1.args
            rate=bank_rate(v.board.ports,b,p,sell)
            hh[sell]-=rate;hh[buy]+=1
            credit=(4-rate)/2
        elif k=="buy":
            hh=[x-y for x,y in zip(h,COSTS["buy"])]
        d=((score-old_score)/7,*shared,*(float(k==l) for l in KINDS),
           ready(tuple(hh))-ready(post),min(hh[:2])-min(post[:2]),credit)
        out.append((a1,d))
    return tuple(out)

def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid road payback pack")
    w,f=cfg["weights"],cfg["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or
        any(type(x) not in (int,float) or not isfinite(x) or abs(x)>16 for x in w) or
        type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2):
        raise ValueError("Invalid road payback coefficients")
    return tuple(w),f

class RoadPaybackBot(WinningOfferBot):
    def __init__(self,*args,offer,payback):
        super().__init__(*args,offer=offer)
        self.payback=payback
        self.last_payback=()
        self.shadow_off=False
        self.queries=0
        self.adjusted=0
        self.changed_turn=-1

    def choose(self,v):
        self.last_payback=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        w,f=self.payback
        if self.shadow_off or self.changed_turn==v.turn or not any(w):return a
        rows=menu(self,v,a,protected)
        if not rows:return a
        self.queries+=1
        gain,b=max(((sum(c*x for c,x in zip(w,d)),b) for b,d in rows),key=lambda t:t[0])
        if gain<=f:return a
        self.last_payback=(a,b,gain)
        self.changed_turn=v.turn
        self.adjusted+=1
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RoadPaybackBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),payback=configure(cfg["road_payback"]))
