"""Spend or hold in the midgame race for Longest Road."""
from functools import lru_cache
from math import isfinite
from board import INCIDENT,settlement_site_open
from planning_certified_finish import initial,advance
from simulator import COSTS,Game,available_road_sites,longest_road
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer

ARCH="planning-road-tempo-v1"
KINDS=("road","end","bank","city","settlement")
FEATURES=("legacy",*KINDS,"road_length","distance_to_award","award_now","one_edge","two_edges",
          "funded_one","funded_two","one_road_retake","settlement_cut","cut_to_lose","city_progress",
          "settlement_progress","road_stock","hand_size","points","rival_points")
ROAD=COSTS["road"]

@lru_cache(maxsize=16384)
def length(b,r,p):
    return longest_road(b,r,p)

def add(r,e,p):
    return r[:e]+(p,)+r[e+1:]

@lru_cache(maxsize=4096)
def one(b,r,p):
    return tuple(sorted(((length(b,add(r,e,p),p),e) for e in available_road_sites(b,r,p)),reverse=True))

@lru_cache(maxsize=4096)
def road_distance(b,r,p,target):
    """Look up a legal path of at most two roads; bound the first-edge fanout."""
    now=length(b,r,p)
    if now>=target:return 0
    step=one(b,r,p)
    if not step:return 3
    if step[0][0]>=target:return 1
    for _,e in step[:8]:
        future=one(b,add(r,e,p),p)
        if future and future[0][0]>=target:return 2
    return 3

def target(lens,p,holder):
    other=max(x for k,x in enumerate(lens) if k!=p)
    return max(5,other+(holder!=p))

def vulnerable(bot,v,b,r,p,lens,holder):
    # An opponent has a lawful route for a one-edge retake. Weight it by
    # turn order and a public hand estimate, never a simulated private hand.
    risk=0.
    for k in range(4):
        if k==p or v.hand_sizes[k]<2 or lens[k]<3:continue
        t=target(lens,k,holder)
        step=one(b,r,k)
        if not step or step[0][0]<t:continue
        belief=bot.beliefs(k)
        ready=sum(w for h,w in belief.items() if h[0] and h[1])/max(1e-10,sum(belief.values()))
        risk=max(risk,(.20+.8*ready)*(1.-.16*((k-p)%4-1)))
    loss=0
    cut=False
    for q,es in enumerate(INCIDENT):
        if sum(r[i]==p for i in es)<2 or not settlement_site_open(b,q):continue
        if not any(r[i] is not None and r[i]!=p and v.hand_sizes[r[i]]>=3 for i in es):continue
        blocked=b[:q]+((next(r[i] for i in es if r[i] is not None and r[i]!=p),1),)+b[q+1:]
        after=length(blocked,r,p)
        loss=max(loss,lens[p]-after)
        cut=cut or after<target(lens,p,holder)
    return risk,min(loss,5)/5,float(cut)


def options(bot,v,a,limit=3.1):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind not in KINDS or not 4<=v.scores[p]<=7 or
        v.turn>111 or bot.last_certificate or bot.last_winning_quote or bot.cert_queue):
        return ()
    if not any(x.kind=="road" for x in v.actions):return ()
    b,r=v.buildings,v.roads
    lens=tuple(length(b,r,k) for k in range(4))
    if lens[p]<3:return ()
    dist=road_distance(b,r,p,target(lens,p,v.road_award))
    if dist>2:return ()
    old=bot.score(v,a,lens)
    if old>=100:return ()
    alt=[(bot.score(v,x,lens)-old,x) for x in v.actions if x!=a and x.kind in KINDS and
         (a.kind=="road" or x.kind=="road")]
    alt=sorted(((gap,x) for gap,x in alt if gap>=-limit and old+gap<100),key=lambda t:-t[0])[:7]
    if not alt:return ()
    root=initial(v)
    def vector(x,gap):
        s=advance(root,p,v.board,x) if x.kind!="end" else root
        own=s.hand
        b,r=s.buildings,s.roads
        aug=tuple(length(b,r,k) for k in range(4))
        h=s.road_holder
        d=road_distance(b,r,p,target(aug,p,h))
        risk,cut,loses=vulnerable(bot,v,b,r,p,aug,h)
        funded=min(own[0],own[1])
        gp=lambda k:1/(1+sum(max(0,c-z) for z,c in zip(own,COSTS[k])))
        return (gap/3,*(float(x.kind==k) for k in KINDS),aug[p]/10,d/3,float(h==p),
                float(d==1),float(d==2),float(d==1 and funded>=1),float(d==2 and funded>=2),
                risk,cut,loses,gp("city"),gp("settlement"),min(4,funded)/4,sum(own)/12,
                s.points/10,max(v.scores[k] for k in range(4) if k!=p)/10)
    ref=vector(a,0)
    ret=[]
    for gap,x in alt:
        w=vector(x,gap)
        if w[6:16]==ref[6:16] and x.kind==a.kind:continue
        ret.append((x,tuple(u-z for u,z in zip(w,ref)),gap,dist))
    return tuple(ret)

def read_tempo(c):
    if not isinstance(c,dict) or set(c)!={"early_weights","win_weights","floor","mix","stage","close"}:
        raise ValueError("Invalid road tempo checkpoint")
    def vec(k):
        w=c[k]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(t) not in (int,float) or not isfinite(t) or abs(t)>25 for t in w):
            raise ValueError("Invalid road tempo weights")
        return tuple(w)
    m,f,s,h=(c[k] for k in ("mix","floor","stage","close"))
    if any(type(x) not in (int,float) or not isfinite(x) for x in (m,f,h)) or not 0<=m<=1 or not 0<=f<=.5 or not 1.0<=h<=3.3 or s not in ("all","buy","hold","simple"):
        raise ValueError("Invalid road tempo limits")
    return vec("early_weights"),vec("win_weights"),m,f,s,h

class RoadTempoBot(WinningOfferBot):
    def __init__(self,*args,offer,road_tempo):
        super().__init__(*args,offer=offer)
        e,w,m,self.road_floor,self.road_stage,self.road_close=road_tempo
        self.road_w=tuple(m*x+(1-m)*y for x,y in zip(e,w))
        self.last_road_override=()
        self.road_turn=None

    def choose(self,v):
        self.last_road_override=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if protected or v.turn==self.road_turn:return a
        rows=options(self,v,a,self.road_close)
        ranked=[]
        for b,x,gap,d in rows:
            if self.road_stage=="buy" and b.kind!="road":continue
            if self.road_stage=="hold" and a.kind!="road":continue
            value=(.20*x[8]-.16*x[7]-.15*x[13]+.12*x[16]+.05*x[0]) if self.road_stage=="simple" else sum(u*z for u,z in zip(self.road_w,x))
            ranked.append((value,gap,b,d))
        if not ranked:return a
        pred,gap,b,d=max(ranked,key=lambda t:t[:2])
        if pred<=self.road_floor:return a
        self.road_turn=v.turn
        self.last_road_override=(a,b,pred,gap,d)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RoadTempoBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),road_tempo=read_tempo(cfg["road_tempo"]))
