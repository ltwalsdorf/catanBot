"""Choose among paid roads by preempting rivals' reachable award challenges."""
from functools import lru_cache
from math import isfinite

from planning_road_finish import lengths,placed
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import available_road_sites,Game,longest_road

ARCH="planning-award-block-v1"


@lru_cache(maxsize=12000)
def reach(buildings,roads,seat):
    """Best legal trail after at most one additional paid road."""
    old=longest_road(buildings,roads,seat)
    return max((longest_road(buildings,placed(roads,seat,e),seat)
                for e in available_road_sites(buildings,roads,seat)),default=old)


def policy_metrics(v,roads,ignore_blocking=False):
    p=v.seat; b=v.buildings
    current=lengths(b,roads)
    holder=Game.award(current,5,v.road_award)
    own=reach(b,roads,p)
    result=.45*(holder==p)+.15*current[p]+.24*own
    base=lengths(b,v.roads)
    # Benefit from excluding an opponent's candidate edge, independently of how
    # much our own trail got longer. Compare best surviving threat, not count.
    if ignore_blocking:return result
    for s in range(4):
        if s==p or base[s]<2:continue
        old=reach(b,v.roads,s)
        if old<4:continue
        future=reach(b,roads,s)
        drop=max(0,old-future)
        # Public score and turn order signal near-term threat, without accessing
        # the opponent's hand composition or conditioning on the unknown roll.
        urgency=(.55+.45*min(1,v.scores[s]/9))*(1. if (s-p)%4==1 else .74)
        result+=drop*urgency*(1. if old>=5 else .55)
    return result


def menu(bot,v,anchor,locked,mode):
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
            or v.offer is not None or anchor.kind not in ("road","end")
            or v.turn<12 or v.scores[v.seat]>=9):
        return ()
    own=v.seat;b=v.buildings;r=v.roads
    roads=tuple(a for a in v.actions if a.kind=="road" and a!=anchor)
    if not roads:return ()
    base=lengths(b,r)
    if base[own]<2 or max(x for i,x in enumerate(base) if i!=own)<2:return ()
    ref=bot.score(v,anchor,base)
    if ref>=100:return ()
    m0=policy_metrics(v,r if anchor.kind=="end" else placed(r,own,anchor.args[0]),mode=="growth")
    out=[]
    for a in roads:
        s=bot.score(v,a,base)
        if s<ref-2.8 or s>=100:continue
        rr=placed(r,own,a.args[0])
        m1=policy_metrics(v,rr,mode=="growth")
        if m1-m0>.001:out.append((a,s-ref,m1-m0))
    return tuple(out)


def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weight"}:raise ValueError("Invalid award block settings")
    m,w=c["mode"],c["weight"]
    if m not in ("block","growth") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=5:
        raise ValueError("Invalid award block range")
    return m,w


class AwardBlockBot(WinningOfferBot):
    def __init__(self,*args,offer,award_block):
        super().__init__(*args,offer=offer)
        self.award_block=award_block
        self.block_info=None
        self.block_turn=-1

    def choose(self,v):
        self.block_info=None
        queued=bool(self.cert_queue)
        a=super().choose(v)
        m,w=self.award_block
        if not w or self.block_turn==v.turn:return a
        opts=menu(self,v,a,queued,m)
        if not opts:return a
        b,gap,delta=max(opts,key=lambda z:(z[1]+w*z[2],z[0].args))
        if gap+w*delta<=.06:b=a
        self.block_info=a,b,gap,delta
        if b!=a:self.block_turn=v.turn
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return AwardBlockBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),award_block=configure(c["award_block"]))
