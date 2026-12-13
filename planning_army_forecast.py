"""Use public next-turn Knight forecasts when protecting or contesting Largest Army."""
from collections import Counter
from itertools import product
from math import comb,exp,isfinite
from board import TILES
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import DECK,Game

ARCH="planning-army-forecast-v1"
FEATURES=("bias","deck_chance","dev_count","recent_buys","aged_buys","age_uncertainty",
          "public_knights_played","use_rate","robber_blocked","robber_rival_block",
          "potential_steal","rival_score","army_swing","army_close","rolls_ahead","game_turn")
AGE=(3,4,5)
SUPPLY=Counter(DECK)

class PublicDev:
    def __init__(self):
        self.turn=0
        self.used=Counter()
        self.buys=[[[],[]] for _ in range(4)]

    def update(self,events):
        for e in events:
            if e.kind=="turn":self.turn+=1
            elif e.kind=="buy":
                for a in self.buys[e.data[0]]:a.append(self.turn)
            elif e.kind=="development":
                s,k=e.data
                self.used[k]+=1
                for idx,a in enumerate(self.buys[s]):
                    legal=[j for j,x in enumerate(a) if x<self.turn]
                    if legal:a.pop(legal[0] if idx==0 else legal[-1])

def pool(v,h):
    known=Counter(card for card,_ in v.development)
    return {k:max(0,n-known[k]-(sum(v.knights_played) if k=="knight" else h.used[k]))
            for k,n in SUPPLY.items()}

def base_probability(unknown,n):
    k=unknown["knight"]; total=sum(unknown.values());n=min(total,n)
    if n<=0 or k<=0:return 0.
    return 1.-(comb(total-k,n)/comb(total,n) if total-k>=n else 0.)

def features(v,h,p,unknown=None):
    unknown=pool(v,h) if unknown is None else unknown
    n=v.development_sizes[p]
    rolls=(p-active_seat(v))%4
    due=v.turn+rolls
    lists=h.buys[p]
    if n and any(len(a)!=n for a in lists):
        lists=[[v.turn-4]*n]*2
    ages=[[max(0,(due-x)//4) for x in a] for a in lists]
    recent=sum(x<2 for a in ages for x in a)*.5
    old=sum(x>=3 for a in ages for x in a)*.5
    uncertainty=abs(sum(ages[0])-sum(ages[1]))
    rob=v.robber
    pip=(6-abs(7-v.board.numbers[rob]))/5 if v.board.numbers[rob] else 0.
    block=[0]*4
    for site in TILES[rob]:
        if (b:=v.buildings[site]) is not None:block[b[0]]+=b[1]
    counts=v.knights_played
    q=list(counts);q[p]+=1
    award=Game.award(q,3,v.army_award)
    gap=max(3,max(counts[s]+1 for s in range(4) if s!=p))-counts[p]
    x=(1.,base_probability(unknown,n),min(n,6)/4,min(recent,4)/3,min(old,5)/4,
       min(uncertainty,10)/8,counts[p]/6,counts[p]/max(2.,v.turn/16),
       pip*block[p]/2,pip*sum(block[s] for s in range(4) if s!=p)/4,
       min(16,sum(v.hand_sizes[s] for s in range(4) if s!=p))/16,
       v.scores[p]/9,float(award==p and v.army_award!=p),max(0,1-gap/4),
       rolls/3,min(155,v.turn)/120)
    return x

def predict(beta,x):
    z=max(-30.,min(30.,sum(a*b for a,b in zip(beta,x))))
    return 1/(1+exp(-z))

def expected(counts,holder,seat,probs,now=False,later=False):
    """Exact sequential award transitions for the eight modeled rival patterns."""
    total=0.
    order=tuple((seat+d)%4 for d in (1,2,3))
    for moves in product((0,1),repeat=3):
        cur=list(counts)
        h=holder
        w=1.
        if now:
            cur[seat]+=1
            h=Game.award(cur,3,h)
        for p,play,i in zip(order,moves,range(3)):
            w*=probs[i] if play else 1-probs[i]
            if play:
                cur[p]+=1
                h=Game.award(cur,3,h)
        before=h
        if later:
            cur[seat]+=1
            h=Game.award(cur,3,h)
        def merit(owner):return 1. if owner==seat else 0. if owner is None else -.30
        total+=w*(.66*merit(before)+.34*merit(h) if later else merit(before))
    return total

def configure(data):
    if not isinstance(data,dict) or set(data)!={"weights","knight","buy","shrink"}:raise ValueError("Invalid army forecast")
    w=data["weights"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>30 for x in w):
        raise ValueError("Invalid forecast coefficients")
    k,b,s=(data[n] for n in ("knight","buy","shrink"))
    if any(type(x) not in (int,float) or not isfinite(x) for x in (k,b,s)) or not 0<=k<=3 or not 0<=b<=3 or not 0<=s<=1:
        raise ValueError("Invalid forecast profile")
    return tuple(w),k,b,s

class ArmyForecastBot(WinningOfferBot):
    def __init__(self,*args,offer,army_forecast):
        super().__init__(*args,offer=offer)
        self.army_forecast=army_forecast
        self.public_dev=PublicDev()
        self.shadow_off=False
        self.queries=0
        self.adjusted=0
        self._army_at=None
        self._army_context=None

    def observe(self,v):
        super().observe(v)
        self.public_dev.update(v.events)
        self._army_at=None

    def context(self,v):
        if self._army_at is not v:
            self._army_at=v
            p=v.seat
            unknown=pool(v,self.public_dev)
            w,_,_,shrink=self.army_forecast
            probs=[]
            for d in (1,2,3):
                q=(p+d)%4
                n=v.development_sizes[q]
                if not n or not unknown["knight"]:probs.append(0.);continue
                x=features(v,self.public_dev,q,unknown)
                probs.append((1-shrink)*predict(w,x)+shrink*.55*x[1])
            self._army_context=(tuple(probs),unknown["knight"]/max(1,sum(unknown.values())))
        return self._army_context

    def score(self,v,a,road_lengths=None):
        base=super().score(v,a,road_lengths)
        _,knight,buy,_=self.army_forecast
        p=v.seat
        n=v.knights_played[p]
        if (self.shadow_off or base>=100 or v.offer is not None or active_seat(v)!=p or
            a.kind not in ("knight","buy") or not 5<=v.scores[p]<=9 or n<2 or
            (a.kind=="knight" and not knight) or (a.kind=="buy" and (not buy or v.phase!="main"))):
            return base
        counts=v.knights_played
        need=max(3,max(counts[t] for t in range(4) if t!=p)+(v.army_award!=p))
        if not need-2<=n<=need+1:return base
        held=sum(c=="knight" and t<v.turn for c,t in v.development)
        reserve=sum(c=="knight" for c,_ in v.development)
        probs,pdraw=self.context(v)
        q=list(counts);q[p]+=1
        takes_now=Game.award(q,3,v.army_award)==p and v.army_award!=p
        args=(counts,v.army_award,p,probs)
        if a.kind=="knight":
            # Discount already-recognized immediate army gains; keep the
            # forecast's otherwise-missed ability to defend an existing award.
            gain=expected(*args,now=True,later=reserve>=2)-expected(*args,later=reserve>=1)
            delta=knight*(gain-(.55 if takes_now else 0))
            if v.phase=="roll":delta*=.70
        else:
            if reserve or not pdraw:return base
            gain=expected(*args,later=True)-expected(*args)
            delta=buy*pdraw*gain
        self.queries+=1
        self.adjusted+=abs(delta)>1.e-8
        return base+max(-2.4,min(2.4,delta))

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return ArmyForecastBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),army_forecast=configure(cfg["army_forecast"]))
