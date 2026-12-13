"""Compact two-head nonlinear residual for ordinary purchase decisions."""
from math import isfinite,tanh
from planning_action_value import acts,context,features,LOCAL,KINDS
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH="planning-neural-purchase-v1"
WIDTH=8
DIM=10+len(LOCAL)+len(KINDS)
FAMILIES=("linear","terminal","multitask")

def allowed(bot,v,a,queued=False):
    return (not queued and not bot.last_certificate and not bot.last_winning_quote and
            v.phase=="main" and v.offer is None and v.scores[v.seat]<=8 and a.kind in KINDS)

def encode(bot,v,a,score,ctx):
    x=features(bot,v,a,score,ctx)
    k=KINDS.index(a.kind)
    return (*x[:10],*x[10+k*len(LOCAL):10+(k+1)*len(LOCAL)],
            *(float(k==j) for j in range(len(KINDS))))

def candidates(bot,v,a):
    opts=acts(bot,v,a)
    if not opts:return (),()
    ctx=context(v)
    return encode(bot,v,a,bot.score(v,a),ctx),tuple(
        (b,encode(bot,v,b,s,ctx),s) for s,b in opts)

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def predict(c,x):
    z=tuple((v-m)*s for v,m,s in zip(x,c["center"],c["scale"]))
    if c["family"]=="linear":
        return dot(c["terminal"],z)
    h=tuple(tanh(dot(w,z)+b) for w,b in zip(c["hidden"],c["bias"]))
    return dot(c["terminal"],h)

def read_net(c):
    if not isinstance(c,dict) or set(c)!={"family","center","scale","hidden","bias","terminal","floor"}:
        raise ValueError("Unexpected neural purchase fields")
    f=c["family"]
    if f not in FAMILIES:raise ValueError("Unexpected family")
    def vec(x,n,lo,hi):
        return (isinstance(x,list) and len(x)==n and
                all(type(v) in (int,float) and isfinite(v) and lo<=v<=hi for v in x))
    dims=DIM if f=="linear" else WIDTH
    if (not vec(c["center"],DIM,-10,10) or not vec(c["scale"],DIM,.05,10)
        or not vec(c["terminal"],dims,-8,8) or
        not vec([c["floor"]],1,0,.5)):
        raise ValueError("Invalid learned inputs")
    if f=="linear":
        if c["hidden"] or c["bias"]:raise ValueError("Linear ablation has no hidden layer")
    elif (not isinstance(c["hidden"],list) or len(c["hidden"])!=WIDTH or
          not all(vec(w,DIM,-8,8) for w in c["hidden"]) or not vec(c["bias"],WIDTH,-8,8)):
        raise ValueError("Invalid learned hidden layer")
    return c

class NeuralPurchaseBot(WinningOfferBot):
    def __init__(self,*args,offer,net):
        super().__init__(*args,offer=offer)
        self.net=net
        self.last_override=()
        self.nn_checks=0

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.last_override=()
        if not allowed(self,v,a,queued):return a
        x,opts=candidates(self,v,a)
        if not opts:return a
        self.nn_checks+=1
        start=predict(self.net,x)
        gain,b=max(((predict(self.net,y)-start,b) for b,y,_ in opts),key=lambda it:it[0])
        if gain<=self.net["floor"]:return a
        self.last_override=(a,b,gain)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return NeuralPurchaseBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),net=read_net(cfg["neural_purchase"]))
