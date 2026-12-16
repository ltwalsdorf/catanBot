"""Translate a learned public next-turn point pace into ordinary purchase priorities."""
from functools import lru_cache
from math import exp,isfinite
from board import INCIDENT,settlement_site_open
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import bank_rate,longest_road

ARCH="planning-pace-response-v1"
FIELDS=("bias","vp","vp8plus","turn","hand","dev","knights","seat_to_act",
        "production","city_rate","settlement_rate","dev_rate","upgrade_live","site_live",
        "best_port","road_near","army_near","stock_x_production","city_x_capacity")
COARSE=8
KINDS=("city","settlement","buy","road")
PROFILES={"tempo":(1.,1.,.18,-.55),"swing":(.42,.70,1.,-.35)}

@lru_cache(maxsize=4096)
def infrastructure(board,b,r,robber):
    prod=production(board,b,robber)
    vals=[]
    for p in range(4):
        h=prod[p]
        live=b.count((p,1))>0 and b.count((p,2))<4
        site=(b.count((p,1))<5 and any(x is None and settlement_site_open(b,i) and
                    any(r[e]==p for e in INCIDENT[i]) for i,x in enumerate(b)))
        port=min(bank_rate(board.ports,b,p,j) for j in range(5))
        road=longest_road(b,r,p)
        vals.append((min(3.,sum(h))/3,min(h[3]/2,h[4]/3)*4,min(h[:4])*3,min(h[2:])*3,
                     float(live),float(site),(4-port)/2.,road))
    return tuple(vals)

def vector(v):
    rows=infrastructure(v.board,v.buildings,v.roads,v.robber)
    own=v.scores[v.seat]-sum(k=="point" for k,t in v.development)
    tally=list(v.scores);tally[v.seat]=own
    out=[]
    for p,q in enumerate(rows):
        public=tally[p]
        qty=min(13,v.hand_sizes[p])/13
        prod,city,settle,dev,upgrade,site,port,road=q
        road_dist=max(5,max(row[-1] for j,row in enumerate(rows) if j!=p)+1)-road
        army_dist=max(3,max(n for j,n in enumerate(v.knights_played) if j!=p)+1)-v.knights_played[p]
        out.append((1.,public/9.,float(public>=8),min(120,v.turn)/120,qty,
                    min(5,v.development_sizes[p])/5,min(5,v.knights_played[p])/5,
                    (v.turn%4==p)*1.,prod,min(1.5,city),min(1.5,settle),min(1.5,dev),upgrade,site,
                    port,float(v.road_award!=p and road_dist<=2),float(v.army_award!=p and army_dist<=2),
                    qty*prod,city*upgrade))
    return tuple(out)

def prob(w,x):
    z=sum(a*b for a,b in zip(w,x))
    return 1/(1+exp(-max(-30.,min(30.,z))))

def pressure(v,rows,w):
    p=v.seat
    pace=[prob(w,x) for x in rows]
    # Be more urgent when rivals are projected to pull ahead; if scores are
    # level, the faster economy generates the signal. No target private cards.
    ours=9*rows[p][1]
    gaps=[(9*rows[q][1]-ours)/4+1.8*(pace[q]-pace[p]) for q in range(4) if q!=p]
    return max(-1.,min(1.,max(gaps)))

def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","scale","profile"}:
        raise ValueError("Invalid pace response checkpoint")
    w,s,m=raw["weights"],raw["scale"],raw["profile"]
    if (not isinstance(w,list) or len(w)!=len(FIELDS) or any(
        type(x) not in (int,float) or not isfinite(x) or abs(x)>24 for x in w
    ) or type(s) not in (int,float) or not isfinite(s) or not 0<=s<=6 or m not in PROFILES):
        raise ValueError("Out-of-range pace response checkpoint")
    return tuple(w),s,m

class PaceBot(WinningOfferBot):
    def __init__(self,*a,offer,pace,**kw):
        super().__init__(*a,offer=offer,**kw)
        self.pace=pace
        self.pace_info=None
        self.last_pace_turn=None

    def choose(self,v):
        self.pace_info=None
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        w,s,mode=self.pace
        if (not s or lock or self.last_certificate or self.last_winning_quote or v.phase!="main"
                or v.offer is not None or max(v.scores)>=9 or a.kind not in KINDS
                or self.last_pace_turn==v.turn):
            return a
        ref=self.score(v,a)
        if ref>=100:return a
        candidates=[(a,0.)]
        preferred={}
        for b in v.actions:
            if b.kind not in KINDS or b.kind==a.kind:continue
            g=self.score(v,b)-ref
            if -4.<=g<100-ref and (b.kind not in preferred or preferred[b.kind][1]<g):
                preferred[b.kind]=(b,g)
        if not preferred:return a
        candidates.extend(preferred.values())
        x=pressure(v,vector(v),w)
        profile=dict(zip(KINDS,PROFILES[mode]))
        b,g=max(candidates,key=lambda z:(z[1]+s*x*(profile[z[0].kind]-profile[a.kind]),z[0]==a))
        gain=g+s*x*(profile[b.kind]-profile[a.kind])
        if gain<=.05:b=a
        if b!=a:self.last_pace_turn=v.turn
        self.pace_info=(a,b,x,gain)
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return PaceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),pace=read(c["pace_response"]))
