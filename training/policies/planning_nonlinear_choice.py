"""Rerank ordinary actions with a paired outcome-fitted nonlinear readout."""
from math import isfinite,tanh
from random import Random
from planning_certified_finish import initial,score
from planning_successor_value import FEATURES,KINDS,eligible,road_length,successor,vector
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-nonlinear-choice-v1"
BASE=6+2*len(FEATURES)
HIDDEN=40
WIDTH=BASE+HIDDEN

def _matrix():
    rng=Random(19847892)
    return tuple((rng.uniform(-.6,.6),tuple(rng.uniform(-.64,.64) for _ in range(BASE))) for _ in range(HIDDEN))
MATRIX=_matrix()

def embed(x):
    return (*x,*(tanh(b+sum(w*v for w,v in zip(ws,x))) for b,ws in MATRIX))

def predict(w,x):
    # The matched linear control has the same raw features and no hidden weights.
    z=embed(x) if any(w[BASE:]) else x
    return sum(u*v for u,v in zip(w,z))

def menu(bot,v,a,queued):
    if v.turn<8 or not eligible(bot,v,a,queued):return ()
    lengths=tuple(road_length(v.buildings,v.roads,p) for p in range(4)) if any(b.kind=="road" for b in v.actions) else None
    best={}
    prior=bot.score(v,a,lengths)
    if prior>=100:return ()
    for b in v.actions:
        if b.kind not in KINDS or b.kind==a.kind:continue
        s=bot.score(v,b,lengths)
        if s>=100 or s<prior-4.:continue
        if b.kind not in best or s>best[b.kind][0]:best[b.kind]=s,b
    if not best:return ()
    root=initial(v)
    base=successor(root,v,a)
    if base is None:return ()
    point=score(base,v.seat)
    x=vector(v,root,a)
    out=[]
    for s,b in sorted(best.values(),key=lambda z:(-z[0],z[1].kind))[:3]:
        q=successor(root,v,b)
        if q is None or score(q,v.seat)<point:continue
        y=vector(v,root,b)
        f=(1.,(s-prior)/4.,min(1.,v.turn/100.),v.scores[v.seat]/9.,max(v.scores)/9.,
            min(1.,sum(v.hand)/12.),*x,*(j-i for i,j in zip(x,y)))
        out.append((b,f))
    return tuple(out)

def read(c):
    if not isinstance(c,dict) or set(c)!={"weights","floor"}:raise ValueError("Invalid nonlinear choice")
    w,f=c["weights"],c["floor"]
    if (not isinstance(w,list) or len(w)!=WIDTH or any(type(z) not in (int,float) or not isfinite(z) or abs(z)>25 for z in w)
        or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid nonlinear-choice coefficients")
    return tuple(w),f

class NonlinearChoiceBot(WinningOfferBot):
    def __init__(self,*args,offer,choice,collect=False):
        super().__init__(*args,offer=offer)
        self.choice=choice
        self.collect=collect
        self.choice_menu=()
        self.choice_info=None
        self.edited_turn=None

    def choose(self,v):
        self.choice_menu=()
        self.choice_info=None
        queued=bool(self.cert_queue)
        a=super().choose(v)
        w,f=self.choice
        if self.edited_turn==v.turn or (not self.collect and not any(w)):return a
        self.choice_menu=menu(self,v,a,queued)
        if not self.choice_menu:return a
        z,b=max(((predict(w,x),b) for b,x in self.choice_menu),key=lambda t:(t[0],t[1].kind,t[1].args))
        if z<=f:b=a
        self.choice_info=a,b,z
        if b!=a:self.edited_turn=v.turn
        return b

def make(seed,seat,c,collect=False):
    return NonlinearChoiceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),choice=read(c["nonlinear_choice"]),collect=collect)

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return make(seed,seat,c)
