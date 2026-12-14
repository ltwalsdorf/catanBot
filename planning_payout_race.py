"""Value legal construction by how often its receipts arrive ahead of rivals'."""
from functools import lru_cache
from math import isfinite,sqrt

from board import TILES,TOUCHES
from planning_certified_finish import advance,initial,score
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-payout-race-v1"
WEIGHT=tuple((6-abs(7-n))/36 for n in range(2,13))


@lru_cache(maxsize=4096)
def payouts(board,buildings,bank,robber):
    """Actual per-seat single-roll receipts with public shortage rule."""
    table=[[[0]*5 for _ in range(4)] for _ in WEIGHT]
    for t,vs in enumerate(TILES):
        n=board.numbers[t]
        if not n or t==robber:continue
        r=board.resources[t]
        for i in vs:
            if buildings[i]:
                p,q=buildings[i]
                table[n-2][p][r]+=q
    for row in table:
        for r,b in enumerate(bank):
            claim=[h[r] for h in row]
            if sum(claim)<=b:continue
            only=[i for i,h in enumerate(claim) if h]
            for p in range(4):
                row[p][r]=b if only==[p] else 0
    return tuple(tuple(tuple(h) for h in row) for row in table)


def value(own,rival,mode):
    """Expected own receipt value, discounted by competing receipt."""
    own_total=sum(w*a for w,a in zip(WEIGHT,own))
    penalty=tuple(1/(1+.55*x) for x in rival)
    if mode=="independent":
        return own_total*sum(w*b for w,b in zip(WEIGHT,penalty))
    return sum(w*a*b for w,a,b in zip(WEIGHT,own,penalty))


def construct(v,root,a,mode):
    t=advance(root,v.seat,v.board,a)
    p=v.seat
    remaining=tuple(range(4))
    rows=payouts(v.board,t.buildings,t.bank,v.robber)
    scarcity=tuple(.8+.2/(1+n) for n in t.hand)
    strengths={s:.30+.70*(v.scores[s]/9)**2 for s in remaining if s!=p}
    ours=[sum(z*w for z,w in zip(h[p],scarcity)) for h in rows]
    # Soft maximum: several players getting cards should matter, without counting
    # three low-scoring rivals as three copies of a close opponent.
    theirs=[sqrt(sum((strengths[s]*sum(h[s]))**2 for s in strengths)) for h in rows]
    return score(t,p), value(ours,theirs,mode)


def menu(bot,v,a,mode,queued):
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="main"
            or v.offer is not None or a.kind not in ("city","settlement") or v.scores[v.seat]>=9):
        return ()
    base=bot.score(v,a)
    if base>=100:return ()
    shortlist=sorted(((bot.score(v,b),b) for b in v.actions if b.kind==a.kind and b!=a),
                     key=lambda z:(-z[0],z[1].args))[:5]
    shortlist=[(s,b) for s,b in shortlist if base-2.5<=s<100]
    if not shortlist:return ()
    root=initial(v)
    before,score0=construct(v,root,a,mode)
    out=[]
    for s,b in shortlist:
        after,score1=construct(v,root,b,mode)
        if after==before:
            out.append((b,s-base,score1-score0))
    return tuple(out)


def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weight"}:
        raise ValueError("Invalid payout race fields")
    m,w=c["mode"],c["weight"]
    if m not in ("joint","independent") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=16:
        raise ValueError("Invalid payout race weights")
    return m,w


class PayoutRaceBot(WinningOfferBot):
    def __init__(self,*args,offer,payout_race):
        super().__init__(*args,offer=offer)
        self.payout_race=payout_race
        self.payout_info=None

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.payout_info=None
        mode,w=self.payout_race
        if not w:return a
        options=menu(self,v,a,mode,queued)
        if not options:return a
        b,gap,delta=max(options,key=lambda z:(z[1]+w*z[2],z[0].args))
        if delta<=0 or gap+w*delta<=.02:b=a
        self.payout_info=(a,b,gap,delta)
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return PayoutRaceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),payout_race=configure(c["payout_race"]))
