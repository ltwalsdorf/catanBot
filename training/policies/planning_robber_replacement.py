"""Choose theft victims by how readily they can replace a stolen build input."""
from functools import lru_cache
from math import isfinite

from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-robber-replacement-v1"


def shift(h,give,take=None,price=1):
    return tuple(n-price*(i==give)+(i==take) for i,n in enumerate(h))


@lru_cache(maxsize=12000)
def material(h,goals):
    return max((v/(1+build_deficit(h,c))**1.35 for c,v in goals),default=0.)


def options(v):
    kinds=tuple(position_build_objectives(v.buildings,v.roads,p) for p in range(4))
    return tuple(tuple((COSTS[k],.55 if k=="buy" else .38 if k=="road" else 1.)
                       for k,w in goals if k!="buy" or v.development_remaining)
                 for goals in kinds)


def restore_odds(h,card,victim_goals,suppliers,mode):
    before=material(h,victim_goals)
    before_restored=material(shift(h,-1,card),victim_goals)
    if before_restored<=before:return 0.
    best=0.
    for beliefs,goals in suppliers:
        hit=0.
        for other,mass in beliefs:
            if not other[card]:continue
            for paid,n in enumerate(h):
                if paid==card or not n:continue
                recovered=shift(h,paid,card)
                if material(recovered,victim_goals)<before+.45*(before_restored-before):
                    continue
                if mode=="matched" and material(shift(other,card,paid),goals)<material(other,goals)-.005:
                    continue
                hit+=mass
                break
        best=max(best,hit)
    # At most one strongest plausible counterparty; not a forced deal.
    return min(.8,.8*best)


def damage(v,victim,beliefs,goals,mode):
    rate=tuple(bank_rate(v.board.ports,v.buildings,victim,r) for r in range(5))
    suppliers=tuple((beliefs[p],goals[p]) for p in range(4) if p not in (victim,v.seat))
    total=0.
    for h,mass in beliefs[victim]:
        if not sum(h):continue
        original=material(h,goals[victim])
        for card,n in enumerate(h):
            if not n:continue
            post=shift(h,card)
            after=material(post,goals[victim])
            loss=original-after
            if loss<=0:continue
            replace=restore_odds(post,card,goals[victim],suppliers,mode)
            if v.bank[card]:
                best=max((material(shift(post,give,card,k),goals[victim]) for give,k in enumerate(rate)
                          if give!=card and post[give]>=k),default=after)
                replace=max(replace,.82*min(1,max(0,(best-after)/loss)))
            total+=mass*(n/sum(h))*loss*(1-replace)
    return total*(.55+.45*v.scores[victim]/9)*(1-.14*((victim-v.seat)%4-1))


def menu(bot,v,a,queued,mode):
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="robber"
            or a.kind!="robber" or a.args[1] is None):
        return ()
    ref=bot.score(v,a)
    short=[]
    for b in v.actions:
        if b.kind=="robber" and b!=a and b.args[1] is not None:
            z=bot.score(v,b)-ref
            # Test changing victims, keeping a viable steal, and do not sacrifice
            # a much stronger tile in order to chase a speculative market.
            if b.args[1]!=a.args[1] and z>=-2.:short.append((b,z))
    if not short:return ()
    beliefs={p:tuple(sorted(bot.beliefs(p).items(),key=lambda r:-r[1])[:8])
             for p in range(4) if p!=v.seat}
    goals=options(v)
    estimates={p:damage(v,p,beliefs,goals,mode) for p in {a.args[1],*(b.args[1] for b,z in short)}}
    return tuple((b,z,estimates[b.args[1]]-estimates[a.args[1]]) for b,z in short
                 if estimates[b.args[1]]>estimates[a.args[1]])


def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weight"}:
        raise ValueError("Invalid robber replacement fields")
    m,w=c["mode"],c["weight"]
    if m not in ("matched","stock") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid robber replacement weights")
    return m,w


class RobberReplacementBot(WinningOfferBot):
    def __init__(self,*args,offer,robber_replacement):
        super().__init__(*args,offer=offer)
        self.robber_replacement=robber_replacement
        self.replace_info=None

    def choose(self,v):
        self.replace_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        m,w=self.robber_replacement
        if not w:return a
        opts=menu(self,v,a,lock,m)
        if not opts:return a
        b,gap,delta=max(opts,key=lambda z:(z[1]+w*z[2],z[0].args))
        if gap+w*delta<=.06:b=a
        self.replace_info=a,b,gap,delta
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return RobberReplacementBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),robber_replacement=configure(c["robber_replacement"]))
