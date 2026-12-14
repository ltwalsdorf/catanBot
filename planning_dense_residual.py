"""Contrastive terminal-outcome correction to a frozen dense proposal."""
from math import isfinite
from planning_certified_finish import initial,advance
from planning_dense_value import DenseValueBot, KINDS,DIM,candidates,read,sigmoid,state_vector
from planning_trade_defense import active_seat
from planning_winning_offer import (parameters,read_snake,read_cards,read_counter,read_monopoly,
    read_premium,read_defense,read_commit,read_offer,policy as older,WinningOfferBot)

ARCH="planning-dense-residual-v1"
DIRECTIONS=tuple((a,b) for a in KINDS for b in KINDS)
SIZE=3+DIM+len(DIRECTIONS)


def prior_move(bot,v,anchor,prior):
    choices=candidates(bot,v,anchor)
    if not choices:return ()
    weights,mix,floor=prior
    root=initial(v)
    def rating(a):
        features=state_vector(v,advance(root,v.seat,v.board,a))
        return sigmoid(sum(x*y for x,y in zip(weights,features))),features
    base,x=rating(anchor)
    ranked=[]
    for gap,a in choices:
        val,y=rating(a)
        delta=val-base
        ranked.append((gap+mix*delta,a,delta,y,gap))
    gain,a,delta,y,gap=max(ranked,key=lambda z:z[0])
    if gain<=floor:return ()
    direction=(anchor.kind,a.kind)
    f=(1.,delta,gap,*(q-p for p,q in zip(x,y)),*(float(z==direction) for z in DIRECTIONS))
    return a,f,gain,base,delta


def configure(value):
    if not isinstance(value,dict) or set(value)!={"weights","threshold"}:
        raise ValueError("Invalid residual settings")
    w,t=value["weights"],value["threshold"]
    if (not isinstance(w,(list,tuple)) or len(w)!=SIZE or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>100 for x in w)
        or type(t) not in (int,float) or not isfinite(t) or not -.2<=t<=.3):
        raise ValueError("Invalid residual range")
    return tuple(w),t


def eligible(bot,v,a,locked):
    return (not locked and not bot.last_certificate and not bot.last_winning_quote and
            a.kind in KINDS and v.phase=="main" and v.offer is None and v.seat==active_seat(v) and
            14<=v.turn<165 and max(v.scores)<9)


class DenseResidualBot(DenseValueBot):
    def __init__(self,*args,residual,**kwargs):
        super().__init__(*args,**kwargs)
        self.residual=residual
        self.residual_info=None

    def choose(self,v):
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=WinningOfferBot.choose(self,v)
        self.residual_info=None
        if self.dense_off or self.dense_turn==v.turn or not eligible(self,v,a,lock):
            return a
        p=prior_move(self,v,a,self.dense)
        if not p:return a
        alt,x,gap,_,delta=p
        w,t=self.residual
        q=sum(k*g for k,g in zip(w,x))
        b=alt if q>t else a
        self.residual_info=(a,b,alt,gap,delta,q)
        if b!=a:self.dense_turn=v.turn
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")=="planning-dense-value-v1":
        from planning_dense_value import policy as dense
        return dense(seed,seat,cfg)
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return DenseResidualBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),dense=read(cfg["dense_value"]),residual=configure(cfg["dense_residual"]))
