"""Evaluate early development purchases with a first-seven spending counterfactual."""
from functools import lru_cache
from math import isfinite
from board import TILES
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,bundle
from weighted_bot import build_deficit,build_objectives

ARCH="planning-purchase-window-v1"
BUY=Action("buy")
END=Action("end")
KINDS=("end","road","bank","settlement","city")
FEATURES=("bias","score_gap","points","hand","buy_production","city_production","knights_owned",
          "knights_short","preserved_progress","buy_ends_safe","risk_reduction","same_loss_no_income","same_cost",
          *(f"alternative_{k}" for k in KINDS))
RISK=(9,10,11)

def discard_at_seven(hand_size):
    return hand_size//2 if hand_size>7 else 0

@lru_cache(maxsize=4096)
def mass_income(board,buildings,robber,bank,seat):
    """Exact public bank allocation for one repeated current-board non-seven roll."""
    out={}
    for number in range(2,13):
        if number==7:continue
        demand=[[0]*5 for _ in range(4)]
        for t,nodes in enumerate(TILES):
            if t==robber or board.numbers[t]!=number:continue
            r=board.resources[t]
            for v in nodes:
                if (b:=buildings[v]) is not None:demand[b[0]][r]+=b[1]
        mine=demand[seat]
        awarded=sum(q if sum(x[r] for x in demand)<=bank[r] else
                    min(q,bank[r]) if sum(x[r]>0 for x in demand)==1 else 0
                    for r,q in enumerate(mine))
        out[awarded]=out.get(awarded,0)+(6-abs(7-number))/36
    return tuple(sorted(out.items()))

def loss_first_seven(mass,hand,depth=3):
    """A first-seven snapshot, not a forecast of actual robber or future board behavior."""
    loss=0.;dist={hand:1.}
    for _ in range(depth):
        loss+=sum(p*discard_at_seven(h)/6 for h,p in dist.items())
        new={}
        for h,p in dist.items():
            for k,q in mass:new[h+k]=new.get(h+k,0.)+p*q
        dist=new
    return loss

def funded_after(v,a):
    if a.kind=="bank":
        give,take=a.args
        n=bank_rate(v.board.ports,v.buildings,v.seat,give)
        return change(v.hand,bundle([give]*n),bundle([take]))
    if a.kind in COSTS:return change(v.hand,give=COSTS[a.kind])
    return v.hand

def eligible(bot,v,a,queued=False):
    return (not queued and not bot.last_certificate and not bot.last_winning_quote and
            v.phase=="main" and v.offer is None and v.turn<=64 and v.scores[v.seat]<=7 and
            a.kind in KINDS and sum(v.hand)>=6 and BUY in v.actions)

def encode(bot,v,a):
    buy,other=funded_after(v,BUY),funded_after(v,a)
    gap=max(-2.,min(2.,(bot.score(v,BUY)-bot.score(v,a))/4))
    inc=production(v.board,v.buildings,v.robber)[v.seat]
    held=sum(k=="knight" for k,t in v.development)
    needed=max(3,max(n for p,n in enumerate(v.knights_played) if p!=v.seat)+1)-v.knights_played[v.seat]-held
    goals=[(k,w) for k,w in build_objectives(v) if k in ("settlement","city") and w>=4 and k!=a.kind]
    def progress(h):
        return max((1/(1+build_deficit(h,COSTS[k])) for k,w in goals),default=0.)
    mass=mass_income(v.board,v.buildings,v.robber,v.bank,v.seat)
    thin=sum(other);after=sum(buy)
    risk=loss_first_seven(mass,thin)-loss_first_seven(mass,after)
    return (1.,gap,v.scores[v.seat]/10,min(1.4,sum(v.hand)/10),min(1.,min(inc[2:])*4),
            min(1.,min(inc[3:])*4),min(1.,held/3),min(1.,max(0.,needed)/4),
            progress(buy)-progress(other),float(after<=7)/2,
            risk/2,(discard_at_seven(thin)-discard_at_seven(after))/5,float(thin==after),
            *(float(k==a.kind) for k in KINDS))

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor","min_hand","protected_build"}:
        raise ValueError("Invalid purchase window settings")
    w,f,m,b=(raw[x] for x in ("weights","floor","min_hand","protected_build"))
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or
        any(type(x) not in (int,float) or not isfinite(x) or abs(x)>8 for x in w) or
        type(f) not in (int,float) or not isfinite(f) or not .0<=f<=.5 or
        type(m) is not int or not 6<=m<=11 or type(b) is not bool):
        raise ValueError("Invalid fitted purchase window")
    return tuple(w),float(f),m,b

class PurchaseWindowBot(WinningOfferBot):
    def __init__(self,*args,offer,window):
        super().__init__(*args,offer=offer)
        self.window_weights,self.window_floor,self.min_hand,self.protected_build=window
        self.replaced_at=-20
        self.last_window=()
        self.window_checks=0

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.last_window=()
        if not eligible(self,v,a,queued) or v.turn-self.replaced_at<12 or sum(v.hand)<self.min_hand:
            return a
        if self.protected_build and a.kind in ("settlement","city"):return a
        self.window_checks+=1
        x=encode(self,v,a)
        predicted=sum(w*q for w,q in zip(self.window_weights,x))
        if predicted<=self.window_floor:return a
        self.replaced_at=v.turn
        self.last_window=(a,BUY,predicted,x[10])
        return BUY

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return PurchaseWindowBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),window=configure(cfg["purchase_window"]))
