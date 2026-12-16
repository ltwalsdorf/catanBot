"""Use a public two-lap scoring-build forecast to prioritize robber denial."""
from functools import lru_cache
from math import exp,isfinite
from board import TILES
from planning_counteroffer import possible_builds
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate,covers

ARCH="planning-build-horizon-v1"
SHORT=("bias","score","hand","half_turn","own_score")
LONG=SHORT+("city_now","settlement_now","income","ore_grain","wood_brick","blocked_loss","high_hand",
            "dev_hand","ready","near_ready","good_port","liquidity")


def sigmoid(x):
    return 1/(1+exp(-max(-24.,min(24.,x))))


@lru_cache(maxsize=4096)
def geometry(board,buildings,roads,robber,rival):
    rates=production(board,buildings,robber)[rival]
    open_rates=production(board,buildings,-1)[rival]
    ports=tuple(bank_rate(board.ports,buildings,rival,r) for r in range(5))
    return rates,max(0.,sum(open_rates)-sum(rates)),ports


def features(bot,v,rival):
    p=v.seat
    if p==rival:
        raise ValueError("A rival must be an opponent")
    size=v.hand_sizes[rival]
    basic=(1.,v.scores[rival]/10,min(size,14)/10,((rival-p)%4)/3,v.scores[p]/10)
    ready,near,liquid=0.,0.,0.
    rates,lost,ports=geometry(v.board,v.buildings,v.roads,v.robber,rival)
    goals=possible_builds(v,rival)
    costs=[COSTS[k] for k in goals]
    hands=sorted(bot.beliefs(rival).items(),key=lambda x:-x[1])[:16]
    mass=sum(w for _,w in hands)
    if mass:
        for h,w in hands:
            if costs:
                gap=min(sum(max(0,y-x) for x,y in zip(h,c)) for c in costs)
                ready+=w*(gap==0)
                near+=w*(gap==1)
            liquid+=w*any(n>=rate for n,rate in zip(h,ports))
    return (*basic,float("city" in goals),float("settlement" in goals),sum(rates),
            min(rates[3],rates[4]),min(rates[0],rates[1]),lost,float(size>7),
            min(1.,v.development_sizes[rival]/4),ready/max(mass,1.e-12),
            near/max(mass,1.e-12),float(min(ports)<=3),liquid/max(mass,1.e-12))


def menu(bot,v,anchor,*,locked,w):
    if type(locked) is not bool or len(w) not in (len(SHORT),len(LONG)):
        raise ValueError("Invalid lock or forecast width")
    if (locked or bot.last_winning_quote or bot.last_certificate or v.phase!="robber" or
            anchor.kind!="robber" or max(v.scores)>=9):
        return ()
    base=bot.score(v,anchor)
    if base>=100:
        return ()
    legal=[(x,bot.score(v,x)) for x in v.actions if x.kind=="robber" and x!=anchor]
    legal=[(x,s) for x,s in legal if base-2.3<=s<100]
    if not legal:
        return ()
    risk={p:sigmoid(sum(a*b for a,b in zip(w,features(bot,v,p)))) for p in range(4) if p!=v.seat}
    # Rank beyond the score already in the released heuristic. Center across
    # opponents so a uniformly bullish forecast cannot boost all blocks.
    center=sum(risk.values())/len(risk)
    def bonus(a):
        tile,victim=a.args
        num=v.board.numbers[tile]
        pip=(6-abs(7-num))/5 if num else 0.
        effect=pip*sum(b[1]*(risk[b[0]]-center) for vtx in TILES[tile]
                       if (b:=v.buildings[vtx]) and b[0] in risk)
        return effect+.25*(risk[victim]-center if victim in risk else 0.)
    start=bonus(anchor)
    return tuple((a,s-base,bonus(a)-start) for a,s in legal)


def select(a,options,*,weight):
    row=max(options,key=lambda x:(x[1]+weight*x[2],repr(x[0].args)),default=None)
    if row is None:return a
    b,prior,delta=row
    return b if prior+weight*delta>.035 else a


def configure(x):
    if not isinstance(x,dict) or set(x)!={"weights","gain"}:
        raise ValueError("Invalid build horizon configuration")
    w,g=x["weights"],x["gain"]
    if (not isinstance(w,list) or len(w) not in (len(SHORT),len(LONG)) or
            any(type(x) not in (float,int) or not isfinite(x) or abs(x)>36 for x in w) or
            type(g) not in (float,int) or not isfinite(g) or not 0<=g<=14):
        raise ValueError("Invalid forecast weight")
    return tuple(w),g


class BuildHorizonBot(WinningOfferBot):
    def __init__(self,*args,offer,build_horizon):
        super().__init__(*args,offer=offer)
        self.build_horizon=build_horizon
        self.horizon_info=None

    def choose(self,v):
        self.horizon_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        w,g=self.build_horizon
        if not g:
            return a
        opts=menu(self,v,a,locked=locked,w=w)
        b=select(a,opts,weight=g)
        if opts:
            self.horizon_info=a,b
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return BuildHorizonBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),build_horizon=configure(c["build_horizon"]))
