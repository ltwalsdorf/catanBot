"""Forecast the public aggregate of rival cards before spending Monopoly."""
from math import isfinite
from planning_monopoly import gained_value,options,take_count
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import build_deficit

ARCH="planning-monopoly-clock-v1"
FEATURES=("bias","rival_stock","stock_curve","projected_income","opp_public_hands",
          "largest_rival_hand","own_hand","past_spend","past_production","remaining_bank",
          "early_game","open_city","rival_city_grain_or_ore","recent_drain","tick")
STRENGTHS=(.55,1.0,1.6)

class PublicFlow:
    def __init__(self,seat):
        self.seat=seat
        self.turn=0
        self.history=[]
        self.now=[[0]*5,[0]*5]

    def update(self,seen):
        for e in seen:
            k,d=e.kind,e.data
            if k=="turn":
                self.turn+=1
                self.history=(*self.history[-3:],(tuple(self.now[0]),tuple(self.now[1])))
                self.now=[[0]*5,[0]*5]
            elif k in ("gain","build","buy","bank_trade") and d[0]!=self.seat:
                if k=="gain":
                    for r,n in enumerate(d[1]):self.now[0][r]+=n
                elif k=="bank_trade":
                    for r,(g,h) in enumerate(zip(d[1],d[2])):
                        self.now[1][r]+=g
                        self.now[0][r]+=h
                else:
                    for r,n in enumerate(d[-1]):self.now[1][r]+=n

    def recent(self,r):
        return (self.now[0][r]+sum(p[r] for p,_ in self.history),
                self.now[1][r]+sum(h[r] for _,h in self.history),
                self.now[1][r]+(self.history[-1][1][r] if self.history else 0))

def features(v,flow,r):
    p=v.seat
    k=take_count(v,r)
    rate=production(v.board,v.buildings,v.robber)
    exposed=sum(rate[s][r] for s in range(4) if s!=p)
    hands=[v.hand_sizes[s] for s in range(4) if s!=p]
    receipts,paid,drain=flow.recent(r)
    canal=(r in (3,4))*sum(b is not None and b[0]!=p and b[1]==1 for b in v.buildings)/8
    return (1.,k/8,(k/8)**2,exposed,min(sum(hands),33)/20.,min(max(hands),15)/12.,
            min(12,v.hand[r])/8.,min(paid,12)/7.,min(receipts,12)/7.,v.bank[r]/19.,
            max(0.,1-v.turn/80.),float(any(k=="city" for k,_ in options(v,p))),canal,
            min(drain,8)/4.,min(v.turn,140)/100.)

def forecast(v,flow,r,beta):
    x=features(v,flow,r)
    return min(19.,max(0.,take_count(v,r)+sum(a*b for a,b in zip(x,beta))))

def configure(c):
    if not isinstance(c,dict) or set(c)!={"weights","strength","model"}:
        raise ValueError("Invalid monopoly clock settings")
    w,s,m=(c[k] for k in ("weights","strength","model"))
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(v) not in (int,float)
        or not isfinite(v) or abs(v)>24 for v in w) or type(s) not in (int,float)
        or not isfinite(s) or not 0<=s<=2.2 or m not in ("flow","economy")):
        raise ValueError("Invalid monopoly clock coefficients")
    return tuple(w),s,m

ECONOMY_DISABLED=(7,8,13)

def adjust_features(x,mode):
    return x if mode=="flow" else tuple(0. if i in ECONOMY_DISABLED else v for i,v in enumerate(x))

class MonopolyClockBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,clock):
        super().__init__(seed,seat,*args,offer=offer)
        self.clock=clock
        self.flow=PublicFlow(seat)
        self.shadow_off=False
        self.shadow_calls=0
        self.changed_values=0
        self.memo_v=None
        self.memo=None

    def observe(self,v):
        super().observe(v)
        self.flow.update(v.events)
        self.memo_v=None

    def score(self,v,a,road_lengths=None):
        base=super().score(v,a,road_lengths)
        w,s,mode=self.clock
        if (self.shadow_off or not s or a.kind!="monopoly" or v.phase!="main" or
                active_seat(v)!=v.seat or v.offer is not None or base>=100 or
                not 3<=v.scores[v.seat]<8 or max(v.scores)>=9):
            return base
        r=a.args[0]
        n=take_count(v,r)
        if n==0:return base
        if self.memo_v is not v:
            p=v.seat
            goals=options(v,p)
            def merit(k,count):
                h=tuple(x+(count if i==k else 0.) for i,x in enumerate(v.hand))
                rate=bank_rate(v.board.ports,v.buildings,p,k)
                utility=gained_value(v.hand,h,goals)
                conversion=.12*max(0.,h[k]-1)/rate
                return .26*count+.75*utility+conversion
            actual=tuple(merit(k,take_count(v,k)) for k in range(5))
            future=tuple(merit(k,min(19.,max(0.,take_count(v,k)+sum(x*y for x,y in zip(
                adjust_features(features(v,self.flow,k),mode),w))))) for k in range(5))
            self.memo_v=v
            self.memo=actual,future
        actual,future=self.memo
        pressure=max(v.scores)
        travel=.86-.09*max(0,pressure-6)
        gain=max(-1.6,min(1.6,actual[r]-travel*max(future)))
        self.shadow_calls+=1
        self.changed_values+=abs(gain)>1e-8
        return base+s*gain

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return MonopolyClockBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),clock=configure(cfg["monopoly_clock"]))
