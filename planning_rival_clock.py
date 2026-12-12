"""Estimate a rival's chance to finish before our next turn, using public data."""
from functools import lru_cache
from math import exp,isfinite
from board import TILES
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_counteroffer import possible_builds,change_in_finish
from planning_trade_defense import active_seat,payer_bundles
from resource_tracker import change
from simulator import Action,COSTS,Game,SEATS,bank_rate,covers,longest_road
from weighted_bot import build_deficit

FEATURES=("bias","visible_vp","visible_nine","relative_seat","already_rolling","hand_cards",
          "dev_count","deck_remaining","ready_points","after_one_roll_points","two_point_funds",
          "bank_ready","after_one_roll_bank_ready","largest_army_on_next_knight","can_gain_road",
          "hot_production","spare_after_funding","own_vp","not_public_leader","high_hand_roll7")
PAIR=("bias","risk_change","risk_after","own_immediate","own_buy","net_gift","trade_value","rival_active")


def logistic(z):return 1/(1+exp(-max(-24.,min(24.,z))))


@lru_cache(maxsize=512)
def dice_income(board,buildings,robber,bank,seat):
    rows=[]
    for roll in range(2,13):
        claims=[[0]*5 for _ in SEATS]
        if roll!=7:
            for tile,num in enumerate(board.numbers):
                if num!=roll or tile==robber:continue
                for i in TILES[tile]:
                    b=buildings[i]
                    if b:claims[b[0]][board.resources[tile]]+=b[1]
        got=tuple(claims[seat][r] if sum(h[r] for h in claims)<=bank[r] else
                  min(bank[r],claims[seat][r]) if sum(h[r]>0 for h in claims)==1 else 0 for r in range(5))
        rows.append((roll,6-abs(7-roll),got))
    return tuple(rows)


@lru_cache(maxsize=1024)
def lengths(buildings,roads):return tuple(longest_road(buildings,roads,p) for p in SEATS)


def vector(bot,v,rival,terms=None):
    # When projecting an accepted trade, condition BOTH before and after on
    # the very same public posterior hands being able to make the payment.
    goals=tuple(COSTS[k] for k in possible_builds(v,rival))
    if v.development_remaining: buy=COSTS["buy"]
    else:buy=None
    active=active_seat(v)
    elapsed=(rival-active)%4
    active_main=(rival==active and v.phase=="main")
    incoming=dice_income(v.board,v.buildings,v.robber,v.bank,rival)
    rates=tuple(bank_rate(v.board.ports,v.buildings,rival,r) for r in range(5))
    points=v.scores[rival]
    high_taker=v.hand_sizes[rival]
    distribution=bot.beliefs(rival)
    kept=[]
    for h,m in sorted(distribution.items(),key=lambda t:-t[1])[:20]:
        if terms is not None:
            pay,receive,project=terms
            if not covers(h,pay):continue
            if project:h=change(h,pay,receive)
        kept.append((h,m))
    mass=sum(m for _,m in kept)
    if terms is not None and mass<=1e-8:return None
    if not mass:
        kept=[((0,0,0,0,0),1.)];mass=1.
    if terms is not None and terms[2]:
        high_taker+=sum(terms[1])-sum(terms[0])
    def in_range(h):
        return any(covers(h,c) for c in goals)
    def bankable(h):
        for cost in goals:
            shortage=sum(max(0,k-n) for n,k in zip(h,cost))
            if shortage==0:return True
            if shortage==1:
                r=next(i for i,k in enumerate(cost) if h[i]<k)
                if v.bank[r]>0 and any(i!=r and h[i]-cost[i]>=rate for i,rate in enumerate(rates)):
                    return True
        return False
    ready=rollready=two=pb=ra=spare=buy_ready=0.
    for h,m in kept:
        a=in_range(h)
        ready+=m*a
        two+=m*any(covers(h,tuple(x+y for x,y in zip(c,d))) for c in goals for d in goals)
        b=bankable(h)
        pb+=m*b
        if a:spare+=m*max(0,sum(h)-4)/8
        buy_ready+=m*(bool(buy) and covers(h,buy))
        if active_main or (a and b and sum(h)<=7):
            rollready+=m*a;ra+=m*b
        else:
            for roll,pip,got in incoming:
                if roll==7 and sum(h)>7:continue
                updated=tuple(a0+b0 for a0,b0 in zip(h,got))
                rollready+=m*pip/36*in_range(updated)
                ra+=m*pip/36*bankable(updated)
    armies=list(v.knights_played);armies[rival]+=1
    army=float(v.army_award!=rival and Game.award(armies,3,v.army_award)==rival)
    roads=lengths(v.buildings,v.roads)
    road_other=max(roads[p] for p in SEATS if p!=rival)
    road_gap=max(0,max(5,road_other+(v.road_award is not None))-roads[rival])
    hot=sum(p*sum(g) for _,p,g in incoming)/36
    return (1.,points/10,float(points>=9),elapsed/3,float(active_main),min(1.3,high_taker/11),
           min(1.,v.development_sizes[rival]/5),(v.development_remaining/25)*(.5+.5*buy_ready/mass),
           ready/mass,rollready/mass,two/mass,pb/mass,ra/mass,army*min(1.,v.development_sizes[rival]/2),
           (max(0,3-road_gap)/3)*(v.road_award!=rival),min(1.5,hot),min(1.,spare/mass),
           v.scores[v.seat]/10,float(points<max(v.scores[p] for p in SEATS if p!=v.seat)),
           float(high_taker>7 and not active_main))


def assess(bot,v,a):
    if v.phase!="main" or v.offer is None or a.kind not in ("accept","confirm"):return None
    rival,give,take=payer_bundles(v.offer,v.seat)
    if v.scores[rival]<7 or not covers(v.hand,give):return None
    decline=Action("reject" if a.kind=="accept" else "cancel")
    if decline not in v.actions:return None
    own=change(v.hand,give,take)
    ready=change_in_finish(v.hand,own,possible_builds(v,v.seat))
    if ready and v.scores[v.seat]>=9 and active_seat(v)==v.seat:return None
    pre=vector(bot,v,rival,(take,give,False))
    post=vector(bot,v,rival,(take,give,True))
    if pre is None or post is None:return None
    buy=bool(v.development_remaining and covers(own,COSTS["buy"]) and not covers(v.hand,COSTS["buy"]))
    other=(float(ready),float(buy),(sum(give)-sum(take))/3,
          max(-1.,min(1.,bot.own_value(v,rival,give,take)/5)),float(rival==active_seat(v)))
    return decline,pre,post,other


def decision_features(w,pre,post,other):
    p,q=[logistic(sum(a*b for a,b in zip(w,x))) for x in (pre,post)]
    return (1.,q-p,q,*other)


def read_clock(c):
    if not isinstance(c,dict) or set(c)!={"risk","choice","floor","min_risk"}:raise ValueError("Invalid rival clock fields")
    def vec(key,n):
        w=c[key]
        if not isinstance(w,list) or len(w)!=n or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>35 for x in w):
            raise ValueError("Invalid clock vector")
        return tuple(w)
    f,m=c["floor"],c["min_risk"]
    if type(f) not in (float,int) or type(m) not in (float,int) or not isfinite(f) or not isfinite(m) or not 0<=f<=.5 or not 0<=m<=.6:
        raise ValueError("Invalid clock thresholds")
    return vec("risk",len(FEATURES)),vec("choice",len(PAIR)),f,m


class RivalClockBot(WinningOfferBot):
    def __init__(self,*args,offer,rival_clock):
        super().__init__(*args,offer=offer)
        self.clock_risk,self.clock_choice,self.clock_floor,self.clock_min=rival_clock
    def choose(self,v):
        self.last_clock=()
        a=super().choose(v)
        if self.last_certificate:return a
        row=assess(self,v,a)
        if not row:return a
        decline,pre,post,oth=row
        x=decision_features(self.clock_risk,pre,post,oth)
        # Intervene only if the legal exchange increases the predicted risk.
        decision=sum(w*z for w,z in zip(self.clock_choice,x))
        if x[1]>0 and x[2]>=self.clock_min and decision>self.clock_floor:
            self.last_clock=(a,decline,x,decision)
            return decline
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-rival-clock-v1":return older(seed,seat,cfg)
    return RivalClockBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),rival_clock=read_clock(cfg["rival_clock"]))
