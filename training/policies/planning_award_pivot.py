"""Compare Longest Road and Largest Army investments on a common likelihood scale."""
from math import comb, isfinite

from planning_road_finish import lengths, placed
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot, parameters, policy as previous,
    read_cards, read_commit, read_counter, read_defense, read_monopoly, read_offer,
    read_premium, read_snake)
from simulator import DECK, Game, SEATS, longest_road

ARCH="planning-award-pivot-v1"
MODES=("road","army","joint","pivot")
WINDOW=3


def config(raw):
    if not isinstance(raw,dict) or set(raw)!={"mode","scale"}:
        raise ValueError("Invalid award-pivot configuration")
    mode,scale=raw["mode"],raw["scale"]
    if mode not in MODES or type(scale) not in (int,float) or not isfinite(scale) or not 0<=scale<=8:
        raise ValueError("Invalid award-pivot parameters")
    return mode,scale


def distribution(p,cap):
    """At most one projected addition per lap, bounded by remaining pieces/supply."""
    ans=[0.]*(WINDOW+1)
    for i in range(WINDOW+1):
        ans[min(i,cap)]+=comb(WINDOW,i)*p**i*(1-p)**(WINDOW-i)
    return tuple(ans)


def race(counts,future,holder,seat,minimum,start):
    """Projected share against all three rivals, with current-holder ties retained.

    An unheld equal-length race gets no credit: the terminal count alone doesn't
    establish who reached that amount first. This pessimism affects the estimate,
    not the simulator's exact award rules.
    """
    out=0.
    for d,p in enumerate(future[seat]):
        c=start+d
        if c<minimum or not p:
            continue
        for i in SEATS:
            if i!=seat:
                cap=c-counts[i]-int(holder!=seat)
                p*=sum(future[i][:max(0,cap+1)])
        out+=p
    return out


def clip(x):
    return max(0.,min(.92,x))


class AwardPivotBot(WinningOfferBot):
    def __init__(self,*args,offer,award_pivot):
        super().__init__(*args,offer=offer)
        self.award_pivot=award_pivot
        self._award_view=None
        self._award_ctx=None
        self.scored={"road":0,"buy":0}

    def choose(self,v):
        self._award_view=None
        self._award_ctx=None
        try:
            return super().choose(v)
        finally:
            self._award_view=None
            self._award_ctx=None

    def prepare(self,v,road_lengths):
        if self._award_view is v:
            return self._award_ctx
        seat=v.seat
        rv=lengths(v.buildings,v.roads) if road_lengths is None else road_lengths
        levels=production(v.board,v.buildings,v.robber)
        held=sum(k=="knight" for k,_ in v.development)
        kn=max(0,DECK.count("knight")-sum(v.knights_played)-held)
        unknown=v.development_remaining+sum(v.development_sizes[i] for i in SEATS if i!=seat)
        chance=min(1.,kn/max(1,unknown)) if v.development_remaining else 0.
        per={k:[] for k in ("road","buy")}
        for i,p in enumerate(levels):
            pieces=max(0,15-v.roads.count(i))
            # No private opponent hands. Use the same production signal across
            # seats; only the deck projection can include public dev holdings.
            per["road"].append(distribution(clip(.95*min(p[0],p[1])+.23*max(p[0],p[1])),pieces))
            latent=0 if i==seat else min(1.,.42*v.development_sizes[i])
            q=clip(chance*(.92*min(p[2],p[3],p[4])+.09)+latent*.36)
            cap=kn if i!=seat else min(kn,v.development_remaining)
            per["buy"].append(distribution(q,cap))
        av=list(v.knights_played);av[seat]+=held
        av=tuple(av)
        rp=race(rv,per["road"],v.road_award,seat,5,rv[seat])
        ap=race(av,per["buy"],v.army_award,seat,3,av[seat])
        self._award_view=v
        self._award_ctx=(rv,av,per,rp,ap,chance)
        return self._award_ctx

    def score(self,v,a,road_lengths=None):
        base=super().score(v,a,road_lengths)
        mode,scale=self.award_pivot
        k=a.kind;seat=v.seat
        if (base>=100 or not scale or k not in ("road","buy") or v.phase!="main" or v.offer is not None
                or not 4<=v.scores[seat]<=7 or (mode=="road" and k!="road") or (mode=="army" and k!="buy")):
            return base
        rv,av,per,rp,ap,chance=self.prepare(v,road_lengths)
        if k=="road":
            edge,=a.args
            new=longest_road(v.buildings,placed(v.roads,seat,edge),seat)
            if new<=rv[seat]:
                return base
            now=list(rv);now[seat]=new
            if v.road_award!=seat and Game.award(now,5,v.road_award)==seat:
                return base
            rp2=race(rv,per["road"],v.road_award,seat,5,new)
            delta=rp2-rp
            other=ap if v.army_award!=seat else 0.
        else:
            if not chance:
                return base
            best=race(av,per["buy"],v.army_award,seat,3,av[seat]+1)
            delta=chance*(best-ap)
            other=rp if v.road_award!=seat else 0.
        if mode=="pivot" and v.scores[seat]>=7:
            # At seven, the other not-yet-owned award is a competing route,
            # so favor improvements to the more viable marginal route.
            delta*=1-.75*other
        if delta>1.e-10:
            self.scored[k]+=1
        return base+scale*max(0.,delta)


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:
        return previous(seed,seat,model)
    return AwardPivotBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        award_pivot=config(model["award_pivot"]))
