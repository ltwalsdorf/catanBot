"""Gate city/settlement replacements on exact, direction-specific evidence."""
from math import isfinite
from planning_certified_finish import initial,score
from planning_successor_value import STATIC,successor,vector
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-build-swap-v1"
DIRECTIONS=("city","settlement")
SIZE=len(STATIC)
FEATURES=("bias","legacy_gap","own_points","rival_points",
          *STATIC,*(f"early:{x}" for x in STATIC[:12]),*(f"pressure:{x}" for x in STATIC[:12]))

def configure(c):
    if not isinstance(c,dict) or set(c)!={"heads","floor"}:
        raise ValueError("Invalid build swap settings")
    h,f=c["heads"],c["floor"]
    if (not isinstance(h,dict) or not set(h)<=set(DIRECTIONS) or
        type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid supported build swap directions")
    for w in h.values():
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>10 for x in w):
            raise ValueError("Invalid build swap weights")
    return {k:tuple(w) for k,w in h.items()},f

def pair(bot,v,anchor,queued=False):
    if (queued or bot.last_certificate or bot.last_winning_quote or
            v.phase!="main" or v.offer is not None or anchor.kind not in DIRECTIONS or
            v.scores[v.seat]>=8 or max(v.scores)>=9):
        return None
    opts=[a for a in v.actions if a.kind in DIRECTIONS and a.kind!=anchor.kind]
    if not opts:return None
    own=v.seat
    b=max(opts,key=lambda a:bot.score(v,a))
    gap=bot.score(v,b)-bot.score(v,anchor)
    if gap < -8:return None
    root=initial(v)
    # Discard claims that replace a higher immediate point outcome.
    if score(successor(root,v,b),own)<score(successor(root,v,anchor),own):
        return None
    x=vector(v,root,anchor);y=vector(v,root,b)
    delta=tuple(z-t for z,t in zip(x,y))
    # Keep the exact ordered comparator and strip constant action identities.
    return b,(1.,gap/6,v.scores[own]/9,max(v.scores[p] for p in range(4) if p!=own)/9,
              *delta[:SIZE],*delta[SIZE+6:])

class BuildSwapBot(WinningOfferBot):
    def __init__(self,*args,offer,build_swap):
        super().__init__(*args,offer=offer)
        self.build_swap=build_swap
        self.last_swap=()
        self.swapped_at=None
        self.exposed=0

    def choose(self,v):
        self.last_swap=()
        queued=bool(self.cert_queue)
        anchor=super().choose(v)
        heads,floor=self.build_swap
        if anchor.kind not in heads or self.swapped_at==v.turn:
            return anchor
        row=pair(self,v,anchor,queued)
        if row is None:return anchor
        a,x=row
        self.exposed+=1
        edge=sum(w*y for w,y in zip(heads[anchor.kind],x))
        if edge<=floor:return anchor
        self.swapped_at=v.turn
        self.last_swap=(anchor,a,edge)
        return a

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return BuildSwapBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),build_swap=configure(cfg["build_swap"]))
