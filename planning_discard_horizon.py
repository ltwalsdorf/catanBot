"""Learn legal discard bundles from the actual time to the player's next turn."""
from collections import Counter
from functools import lru_cache
from math import isfinite
from board import TILES
from resource_tracker import discard_choices
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_objectives
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer

KINDS=("settlement","city","buy","road")
BASE=("wood","brick","wool","wheat","ore","liquidity","scarce","quick","step_gap","legacy")
GROUP=("direct","one_swap","horizon_funded","fixed_robber_funded","robust_if_stolen","partial")
FEATURES=BASE+tuple(f"{k}_{j}" for k in KINDS for j in GROUP)+("on_turn_win","off_turn_growth","late_safe","next_main_after_rival","repeated_seven")
ZERO=(0,)*5
CAP=(1,1,1,2,3)


@lru_cache(maxsize=8192)
def draws(board,buildings,bank,seat,robber):
    """Public claims of each seat. Exact one-roll shortage rule, frozen position."""
    claims=[[[0]*5 for _ in range(4)] for _ in range(13)]
    for i,corners in enumerate(TILES):
        n,r=board.numbers[i],board.resources[i]
        if i==robber or not n:continue
        for vertex in corners:
            p=buildings[vertex]
            if p:claims[n][p[0]][r]+=p[1]
    hist=Counter()
    for n in range(2,13):
        x=[]
        for r,supply in enumerate(bank):
            due=[c[r] for c in claims[n] if c[r]]
            own=claims[n][seat][r]
            x.append(own if sum(due)<=supply else (min(own,supply) if len(due)==1 else 0))
        hist[tuple(x)]+=6-abs(7-n)
    return tuple(sorted(hist.items()))


@lru_cache(maxsize=8192)
def horizon(hist,rolls):
    """Joint income over known turn distance, holding bank/board fixed."""
    mass={ZERO:1}
    for _ in range(rolls):
        then=Counter()
        for a,w in mass.items():
            for b,v in hist:
                then[tuple(min(l,x+y) for l,x,y in zip(CAP,a,b))]+=w*v
        mass=then
    den=36**rolls
    return tuple((a,z/den) for a,z in sorted(mass.items()))


def swap_ready(h,c,rates,stock):
    if covers(h,c):return 1.
    if (sum(max(0,y-x) for x,y in zip(h,c))==1 and
            any(x<y and s for x,y,s in zip(h,c,stock)) and
            any(x-y>=rate for x,y,rate in zip(h,c,rates))):return .78
    return 0.


def portfolios(v):
    count=sum(v.hand)//2
    if sum(v.hand)<=24:
        return discard_choices(v.hand,count)
    # A rare large hand: bound work while preserving alternate resource classes.
    pools={ZERO}
    for _ in range(count):
        nxt={b[:r]+(b[r]+1,)+b[r+1:] for b in pools for r in range(5) if b[r]<v.hand[r]}
        pools=set(sorted(nxt,key=lambda b:(sum(min(2,h-x) for h,x in zip(v.hand,b)),b),reverse=True)[:64])
    return sorted(pools)


def options(v,anchor,count=7):
    if v.phase!="discard" or anchor.kind!="discard" or len(anchor.args)!=5:return ()
    seat=v.seat;delay=(seat-v.turn%4)%4
    goals=dict(build_objectives(v))
    if goals.get("settlement",0)<4:goals.pop("settlement",None)
    if not v.development_remaining:goals.pop("buy",None)
    on_board=tuple(bank_rate(v.board.ports,v.buildings,seat,i) for i in range(5))
    traits=draws(v.board,v.buildings,v.bank,seat,v.robber)
    supply=tuple(sum(h[r]*w/36 for h,w in traits) for r in range(5))
    def simple(d):
        h=tuple(x-y for x,y in zip(v.hand,d))
        b=tuple(x+y for x,y in zip(v.bank,d))
        values=[]
        for k,worth in goals.items():
            c=COSTS[k]
            gap=sum(max(0,y-x) for x,y in zip(h,c))
            values.append(worth*(.74/(1+gap)**2+.26*swap_ready(h,c,on_board,b)))
        quick=(max(values,default=0.)+.15*sum(values)) if values else 0.
        rare=sum(min(t,3)*max(0.,.25-r) for t,r in zip(h,supply))
        simple=quick+.24*rare+.03*sum(min(2,t) for t in h)
        return simple,rare,quick,h,b
    ds=[(simple(d),d) for d in portfolios(v) if d!=anchor.args]
    if not ds:return ()
    ds.sort(key=lambda p:(p[0][0],p[1]),reverse=True)
    # Add one construction-goal champion not already present, so plans
    # where city and settlement compete are actually represented.
    chosen=ds[:max(2,count-2)]
    for k in ("settlement","city"):
        if k not in goals:continue
        c=COSTS[k]
        item=max(ds,key=lambda row:(swap_ready(row[0][3],c,on_board,row[0][4]),
             -sum(max(0,x-y) for x,y in zip(c,row[0][3])),row[0][0]))
        if item not in chosen:chosen.append(item)
    if len(chosen)<count:
        chosen.extend(z for z in ds[:count] if z not in chosen)
    def features(first,d):
        s,rare,q,h,bank=first
        current=horizon(draws(v.board,v.buildings,bank,seat,v.robber),delay)
        clear=horizon(draws(v.board,v.buildings,bank,seat,-1),delay)
        f=[*(x/4 for x in h),sum(min(x,3)/rate for x,rate in zip(h,on_board))/5,rare,q/5,
           sum(abs(x-y) for x,y in zip(d,anchor.args))/8,s/5]
        ready={}
        for k in KINDS:
            if k not in goals:
                f+=[0.]*len(GROUP)
                continue
            c=COSTS[k]
            missing=tuple(max(0,b-a) for a,b in zip(h,c))
            directed=float(not any(missing))
            with_port=swap_ready(h,c,on_board,bank)
            actual=sum(w for x,w in current if covers(x,missing))
            opened=sum(w for x,w in clear if covers(x,missing))
            robust=sum(n for i,n in enumerate(h) if n and n>c[i])/max(1,sum(h)) if directed else 0.
            partial=1/(1+sum(missing))
            ready[k]=(.68*actual+.32*opened)
            f.extend((directed,with_port,ready[k],actual,robust,partial))
        win=max(ready.get("city",0.),ready.get("settlement",0.))
        late=max(0.,v.scores[seat]-6)/3
        strongest=max((v.scores[i] for i in range(4) if i!=seat),default=0)
        repeat=sum(w*(sum(h)+sum(x)>7) for x,w in current)
        return (*f,float(delay==0)*late*win,delay/3*win,late*win,
                (strongest/9)*(delay/3)*q/5,repeat)
    root=simple(anchor.args)
    fx=features(root,anchor.args)
    return tuple((Action("discard",d),tuple(x-y for x,y in zip(features(z,d),fx)),z[0]-root[0],delay)
                 for z,d in chosen[:count])


def read_keep(c):
    if not isinstance(c,dict) or set(c)!={"early_weights","win_weights","mix","floor","stage"}:
        raise ValueError("Invalid discard horizon checkpoint")
    def vector(key):
        w=c[key]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>25 for x in w):
            raise ValueError("Invalid horizon coefficients")
        return tuple(w)
    m,f,s=(c[k] for k in ("mix","floor","stage"))
    if any(type(x) not in (int,float) or not isfinite(x) for x in (m,f)) or not 0<=m<=1 or not 0<=f<=.5 or s not in ("all","own","other","simple"):
        raise ValueError("Invalid discard horizon limits")
    return vector("early_weights"),vector("win_weights"),m,f,s

class DiscardHorizonBot(WinningOfferBot):
    def __init__(self,*args,offer,discard_horizon):
        super().__init__(*args,offer=offer)
        e,w,m,self.keep_floor,self.keep_stage=discard_horizon
        self.keep_w=tuple(m*x+(1-m)*y for x,y in zip(e,w))
        self.last_keep_override=()

    def choose(self,v):
        self.last_keep_override=()
        a=super().choose(v)
        if v.phase!="discard":return a
        delay=(v.seat-v.turn%4)%4
        if (self.keep_stage=="own" and delay) or (self.keep_stage=="other" and not delay):return a
        rows=options(v,a)
        ranked=[(gap/5 if self.keep_stage=="simple" else sum(u*t for u,t in zip(self.keep_w,x)),gap,b)
                 for b,x,gap,d in rows if gap>=-1.2]
        if not ranked:return a
        score,gap,b=max(ranked,key=lambda row:row[:2])
        if score<=self.keep_floor:return a
        self.last_keep_override=(a,b,score,gap,delay)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-discard-horizon-v1":return older(seed,seat,cfg)
    return DiscardHorizonBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),discard_horizon=read_keep(cfg["discard_horizon"]))
