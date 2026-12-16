"""Choose Year of Plenty cards using one/dual-build commitments on a shared budget."""
from functools import lru_cache
from math import isfinite

from board import NEIGHBORS
from planning_certified_finish import advance,initial,score,steps
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-plenty-double-build-v1"


def settings(c):
    exact,w=c["shared"],c["weight"]
    if type(exact) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=20:
        raise ValueError("Invalid double-build settings")
    return exact,w


def pair_ok(a,b):
    if a.args[0]==b.args[0]:return False
    return not (a.kind==b.kind=="settlement" and b.args[0] in NEIGHBORS[a.args[0]])


@lru_cache(maxsize=8192)
def evaluate(st,seat,board,shared):
    """Best post-card spend: up to two point builds and one maritime exchange."""
    start=score(st,seat)
    def builds(s):
        return tuple(a for a in steps(s,seat,board,bank=False) if a.kind in ("city","settlement"))
    def banks(s):
        return tuple(a for a in steps(s,seat,board) if a.kind=="bank")
    best=0.
    # Two builds can use a port newly acquired by the first building.
    # Shared branch checks legality after each payment and piece change.
    roots=[(st,False),*((advance(st,seat,board,a),True) for a in banks(st))]
    for s,paid in roots:
        defined=builds(s)
        for a in defined:
            t=advance(s,seat,board,a)
            gain=score(t,seat)-start
            best=max(best,gain-.12*paid)
            line=[(t,paid)]
            if not paid:
                line.extend((advance(t,seat,board,b),True) for b in banks(t))
            if not shared:
                # Matched upper proxy: compatible distinct construction
                # sites, but counting recipes independently reuses cards.
                if any(pair_ok(a,b) for b in defined):
                    best=max(best,gain+.67-.12*paid)
            else:
                for u,spent in line:
                    for b in builds(u):
                        end=advance(u,seat,board,b)
                        best=max(best,gain+.67*(score(end,seat)-score(u,seat))-.12*spent)
    return best


class PlentyDoubleBuildBot(WinningOfferBot):
    def __init__(self,*args,offer,plenty_double_build):
        super().__init__(*args,offer=offer)
        self.plenty_double_build=plenty_double_build
        self.plenty_double_info=None

    def choose(self,v):
        self.plenty_double_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        shared,w=self.plenty_double_build
        p=v.seat
        if (not w or lock or self.last_certificate or self.last_winning_quote or
            v.phase!="main" or v.offer is not None or a.kind!="plenty" or v.scores[p]>=8):
            return a
        root=initial(v)
        ref=self.score(v,a)
        if ref>=100:return a
        opts=[(x,z) for x in v.actions if x.kind=="plenty" and x!=a
              and ref-4<=(z:=self.score(v,x))<100]
        if not opts:return a
        def utility(x):return evaluate(advance(root,p,v.board,x),p,v.board,shared)
        old=utility(a)
        best,d=a,.035
        for x,z in opts:
            benefit=utility(x)-old
            if benefit>0 and z-ref+w*benefit>d:
                best,d=x,z-ref+w*benefit
        self.plenty_double_info=(a,best)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return PlentyDoubleBuildBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        plenty_double_build=settings(model["plenty_double_build"]))
