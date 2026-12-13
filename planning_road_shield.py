"""Keep an existing Longest Road against legal cuts or rival extensions."""
from functools import lru_cache
from math import isfinite
from board import INCIDENT,settlement_site_open
from planning_road_finish import connected_sites,placed,lengths
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,Game,available_road_sites,longest_road,covers

ARCH="planning-road-shield-v1"
FEATURES=("margin","cut_delta","one_road_delta","two_roads_delta","funded_risk_delta","worst_length_delta",
          "base_funded_risk","base_one_road_threat","own_length_delta","own_length",
          "settlement_access_delta","new_road_vs_end","remaining_hand","own_vp","rival_vp",
          "immediate_rival_risk_delta")

@lru_cache(maxsize=8192)
def extensions(b,r,p):
    """Maximum legal trail after exactly one or two additional road pieces."""
    base=longest_road(b,r,p)
    first=tuple(placed(r,p,e) for e in available_road_sites(b,r,p))
    if not first:return base,base
    one=max(longest_road(b,a,p) for a in first)
    two=max((longest_road(b,placed(a,p,e),p) for a in first for e in available_road_sites(b,a,p)),default=one)
    return one,max(two,one)

@lru_cache(maxsize=8192)
def threats(b,r,seat):
    """Exact one-build cut results and two-road chase for each visible rival."""
    counts=lengths(b,r)
    own=counts[seat]
    result=[]
    for p in range(4):
        if p==seat:continue
        # Two non-touching trails can become one, so current longest length
        # alone cannot rule out a junction. Total pieces gives a safe bound.
        if r.count(p)+2>own:
            one,two=extensions(b,r,p)
        else:
            one=two=counts[p]
        drop=0;cuts=0
        if b.count((p,1))<5:
            for v,t in enumerate(b):
                if t is not None or not settlement_site_open(b,v):continue
                links=tuple(r[e] for e in INCIDENT[v])
                if p not in links or links.count(seat)<2:continue
                nb=b[:v]+((p,1),)+b[v+1:]
                next_count=lengths(nb,r)
                if Game.award(next_count,5,seat)!=seat:
                    cuts+=1;drop=max(drop,own-next_count[seat])
        result.append((p,cuts,int(one>own),int(one<=own<two),drop))
    return tuple(result)

R2=tuple(2*k for k in COSTS["road"])

def readiness(bot,v,p):
    posterior=bot.beliefs(p)
    q=[]
    for cost in (COSTS["settlement"],COSTS["road"],R2):
        n=sum(cost)
        mass=sum(posterior.values())
        if mass:
            estimate=sum(w*(1 if covers(h,cost) else .33 if sum(max(0,a-b) for a,b in zip(cost,h))==1 else .02)
                         for h,w in posterior.items())/mass
        else:
            estimate=.1 if v.hand_sizes[p]+1>=n else .025
        q.append(estimate)
    # Hidden mature Road Building may add two roads. Only the publicly visible
    # number of development cards contributes a small, capped prior.
    q[2]=min(.98,q[2]+.04*min(3,v.development_sizes[p]))
    return tuple(q)

def menu(bot,v,anchor,protected=False):
    if (protected or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or v.offer is not None
        or v.road_award!=v.seat or active_seat(v)!=v.seat or anchor.kind not in ("end","road")
        or not 6<=v.scores[v.seat]<=9 or not 15<=v.turn<=124):
        return ()
    p=v.seat;b=v.buildings;r=v.roads
    alternatives=[a for a in v.actions if a.kind=="road" and a!=anchor]
    if not alternatives:return ()
    original=r if anchor.kind=="end" else placed(r,p,anchor.args[0])
    threats_before=threats(b,original,p)
    if not any(any(z[1:4]) for z in threats_before):return ()
    before_score=bot.score(v,anchor)
    if before_score>=100:return ()
    rivals={q:readiness(bot,v,q) for q,_,_,_,_ in threats_before}
    def values(rows):
        fund=[]
        for q,c,o,t,_ in rows:
            w,s,d=rivals[q]
            prox={1:1.,2:.83,3:.72}[(q-p)%4]
            urgency=.65+.35*v.scores[q]/9
            # Maximum is deliberately not a sum of dependent alternative
            # moves available to the same rival.
            fund.append((max(w*bool(c),s*o,d*t)*prox*urgency,q))
        return (sum(bool(c) for _,c,_,_,_ in rows),sum(o for _,_,o,_,_ in rows),
                sum(t for _,_,_,t,_ in rows),max(k for k,_ in fund),
                max(d for *_,d in rows),next(k for k,q in fund if q==(p+1)%4))
    base=values(threats_before)
    prior_len=lengths(b,original)[p]
    prior_sites=len(connected_sites(b,original,p))
    out=[]
    for a in alternatives:
        s=bot.score(v,a)
        if not before_score-3.5<=s<100:continue
        new=placed(r,p,a.args[0])
        y=values(threats(b,new,p))
        # Need a structural reduction, not just the incumbent's generic
        # road-length bonus. No paid extension of a safe road is added.
        if max(base[i]-y[i] for i in (0,1,2,3,4))<.035 or y[3]>base[3]+.04:continue
        z=lengths(b,new)[p]
        q=len(connected_sites(b,new,p))
        x=((s-before_score)/3.5,(base[0]-y[0])/3,(base[1]-y[1])/3,
           (base[2]-y[2])/3,base[3]-y[3],(base[4]-y[4])/5,base[3],
           base[1]/3,(z-prior_len)/5,prior_len/12,(q-prior_sites)/3,
           float(anchor.kind=="end"),min(10,sum(v.hand)-2)/8,v.scores[p]/9,
           max(v.scores[q] for q in range(4) if q!=p)/9,base[5]-y[5])
        out.append((a,x))
    return tuple(out)

def configure(data):
    if not isinstance(data,dict) or set(data)!={"weights","floor"}:raise ValueError("Invalid road shield")
    w,f=data["weights"],data["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (float,int)
        or not isfinite(x) or abs(x)>16 for x in w) or type(f) not in (int,float)
        or not isfinite(f) or not 0<=f<=1):raise ValueError("Invalid road shield coefficients")
    return tuple(w),f

class RoadShieldBot(WinningOfferBot):
    def __init__(self,*args,offer,shield):
        super().__init__(*args,offer=offer)
        self.shield=shield
        self.shadow_off=False
        self.queries=0
        self.adjusted=0
        self.last_shield=()

    def choose(self,v):
        self.last_shield=()
        pending=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        w,f=self.shield
        if self.shadow_off or not any(w):return a
        options=menu(self,v,a,pending)
        if not options:return a
        self.queries+=1
        def merit(row):return sum(k*d for k,d in zip(w,row[1]))
        best=max(options,key=merit)
        if merit(best)<=f:return a
        self.adjusted+=1
        self.last_shield=(a,best[0],best[1])
        return best[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RoadShieldBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),shield=configure(cfg["road_shield"]))
