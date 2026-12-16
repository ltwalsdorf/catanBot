"""Use joint public dice production to price existing positive-card counters."""
from functools import lru_cache
from math import isfinite,log
from board import TOUCHES
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,covers

ARCH="planning-joint-trade-v1"

@lru_cache(maxsize=512)
def gains(board,buildings,robber,bank):
    """Static exact normal-roll gains, including public bank shortages."""
    out=[]
    for n in range(2,13):
        by=[[0]*5 for _ in range(4)]
        if n!=7:
            for i,b in enumerate(buildings):
                if not b:continue
                for tile in TOUCHES[i]:
                    if tile!=robber and board.numbers[tile]==n:
                        by[b[0]][board.resources[tile]]+=b[1]
        for k,n_stock in enumerate(bank):
            if sum(row[k] for row in by)>n_stock:
                single=sum(bool(row[k]) for row in by)==1
                for row in by:row[k]=min(row[k],n_stock) if single else 0
        out.append(((6-abs(7-n))/36,tuple(map(tuple,by))))
    return tuple(out)

def race(my_flags,their_flags,prob,joint):
    m=sum(p*a for p,a in zip(prob,my_flags))
    t=sum(p*b for p,b in zip(prob,their_flags))
    shared=sum(p*a*b for p,a,b in zip(prob,my_flags,their_flags)) if joint else m*t
    # Active proposer gets to build first when both projects are affordable.
    return m-.60*t-.75*shared

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"joint","mix","floor"} or type(raw["joint"]) is not bool:
        raise ValueError("Invalid joint counter configuration")
    m,f=raw["mix"],raw["floor"]
    if any(type(x) not in (int,float) or not isfinite(x) for x in (m,f)) or not 0<=m<=4 or not 0<=f<=1:
        raise ValueError("Invalid joint counter range")
    return raw["joint"],m,f

def choices(bot,v,a,locked=False):
    o=v.offer
    if (locked or bot.last_certificate or bot.last_winning_quote or not o or a.kind!="counter" or
        o.target!=v.seat or o.maker!=active_seat(v) or max(v.scores)>=9 or
        Action("counter") not in v.actions):
        return ()
    q,give,old=a.args
    if q!=o.maker or sum(give)!=1 or not 2<=sum(old)<=3:return ()
    p=v.seat;good=give.index(1)
    if not covers(v.hand,give):return ()
    hands=bot.beliefs(q)
    verified=sorted(((h,w) for h,w in hands.items() if covers(h,o.give)),key=lambda x:-x[1])
    total=sum(w for _,w in verified)
    if not total:return ()
    hands=verified[:24]
    my_goals=[COSTS[x] for x in possible_builds(v,p) if x in ("city","settlement")]
    opp_goals=[COSTS[x] for x in possible_builds(v,q) if x in ("city","settlement")]
    if not my_goals:return ()
    rolls=gains(v.board,v.buildings,v.robber,v.bank)
    probs=tuple(w for w,_ in rolls)
    def ready(hand,seat,goals):
        return tuple(any(covers(tuple(x+y for x,y in zip(hand,inc[seat])),c) for c in goals) for _,inc in rolls)
    def potential(take):
        ok=[(h,w) for h,w in hands if covers(h,take)]
        mass=sum(w for _,w in ok)
        mf=ready(change(v.hand,give,take),p,my_goals)
        joint=ind=0.
        for h,w in ok:
            rf=ready(change(h,take,give),q,opp_goals)
            ind+=w*race(mf,rf,probs,False)
            joint+=w*race(mf,rf,probs,True)
        return (mass/total,ind/total,joint/total)
    base=potential(old)
    out=[(a,base,bot.own_value(v,q,give,old),0.)]
    for k in range(5):
        if k==good:continue
        for d in (-1,1):
            n=old[k]+d
            if n<0:continue
            take=old[:k]+(n,)+old[k+1:]
            if (not 2<=sum(take)<=min(3,v.hand_sizes[q],bank_rate(v.board.ports,v.buildings,q,good)) or
                not any(x and y for x,y in zip(take,o.give))):
                continue
            vol,ind,joint=potential(take)
            value=bot.own_value(v,q,give,take)
            if vol<max(.08,.32*base[0]) or value<=0 or value<out[0][2]-.45 or not bot.assess(v,q,give,take)[1]:
                continue
            out.append((Action("counter",(q,give,take)),(vol,ind,joint),value,d))
    return out if len(out)>1 else ()

class JointTradeBot(WinningOfferBot):
    def __init__(self,*args,offer,joint):
        super().__init__(*args,offer=offer)
        self.joint_quote=joint
        self.joint_info=None
    def choose(self,v):
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.joint_info=None
        joint,mix,floor=self.joint_quote
        if not mix:return a
        options=choices(self,v,a,locked)
        if not options:return a
        def price(row,j):
            _,(p,ind,real),value,d=row
            return mix*(real if j else ind)+.16*p*min(3,max(0,value))+.07*d+.09*log(.08+p)
        top=options[0];change_=0.
        rows=[]
        for j in (False,True):
            key=lambda row:price(row,j)
            best=max(options,key=key)
            gain=key(best)-key(options[0])
            rows.append((best[0] if gain>floor else a,gain))
            if j==joint and gain>floor:top=best;change_=gain
        self.joint_info=(a,top[0],change_,rows[0][0],rows[1][0],len(options))
        return top[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return JointTradeBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),joint=configure(cfg["joint_trade"]))
