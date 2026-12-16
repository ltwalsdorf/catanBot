"""Account for the cards a victim may save by dropping below the seven limit."""
from collections import Counter
from functools import lru_cache
from math import isfinite

from planning_payout_race import payouts
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-robber-discard-relief-v1"


def settings(c):
    exact,w=c["payout"],c["weight"]
    if type(exact) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=12:
        raise ValueError("Invalid discard relief settings")
    return exact,w


@lru_cache(maxsize=8192)
def loss(h,rolls,draws):
    """Expected discard on the first seven only; stop at target's turn."""
    if rolls<=0:return 0.
    first=(h//2 if h>7 else 0)/6
    return first+sum(w*loss(h+n,rolls-1,draws)/36 for n,w in draws)


def tax(v,move,pre,payout):
    tile,q=move.args
    count=v.hand_sizes[q]
    if count<2:return 0.
    horizon=(q-v.seat)%4+pre
    if not payout:
        moves=((0,30),)
    else:
        rows=payouts(v.board,v.buildings,v.bank,tile)
        hist=Counter()
        for n,y in enumerate(rows,2):
            if n!=7:hist[sum(y[q])]+=6-abs(7-n)
        moves=tuple(sorted(hist.items()))
    relief=loss(count,horizon,moves)-loss(count-1,horizon,moves)
    # The small weight adjustment targets stronger rivals rather than a
    # different distribution of rolls or hidden inventories.
    return relief*(.75+.25*v.scores[q]/9)


class RobberDiscardReliefBot(WinningOfferBot):
    def __init__(self,*args,offer,robber_discard_relief):
        super().__init__(*args,offer=offer)
        self.robber_discard_relief=robber_discard_relief
        self.has_rolled=False
        self.relief_info=None

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="turn":self.has_rolled=False
            elif e.kind=="roll":self.has_rolled=True

    def choose(self,v):
        self.relief_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        payout,w=self.robber_discard_relief
        p=v.seat
        if (not w or lock or self.last_certificate or self.last_winning_quote or v.phase!="robber"
            or active_seat(v)!=p or a.kind!="robber" or a.args[1] is None or v.scores[p]>=8):
            return a
        before=self.score(v,a)
        if before>=100:return a
        options=[(x,z) for x in v.actions if x.kind=="robber" and x.args[1] is not None and x!=a
                 and before-2.5<=(z:=self.score(v,x))<100]
        if not options:return a
        pre=int(not self.has_rolled)
        risk=tax(v,a,pre,payout)
        best,d=a,.025
        for x,z in options:
            # Keep the tile comparison close to the incumbent and limit the
            # overlay to target substitutions: no edits for same-victim moves.
            if x.args[1]==a.args[1]:continue
            improvement=risk-tax(v,x,pre,payout)
            if improvement>0 and z-before+w*improvement>d:
                best,d=x,z-before+w*improvement
        self.relief_info=(a,best,risk)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return RobberDiscardReliefBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        robber_discard_relief=settings(model["robber_discard_relief"]))
