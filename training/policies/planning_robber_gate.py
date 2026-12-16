"""Gate a fitted robber-duration proposal using replicated action outcomes."""
from math import isfinite
from planning_robber_duration import DurationBot, footprint, policy as older, read
from planning_winning_offer import (parameters,read_snake,read_cards,read_counter,read_monopoly,
                                   read_premium,read_defense,read_commit,read_offer)

ARCH="planning-robber-gate-v1"
FEATURES=("bias","pre_roll","early","late","score_gap","blocking_leader","own_block_delta",
          "duration_delta","score_margin","victim_changed","victim_is_leader","victim_next",
          "target_held_development","victim_stock_delta","leader_development","resource_pressure")

def vector(bot,v,info):
    a,b,da,db=info
    p=v.seat; rival=[s for s in range(4) if s!=p]
    hi=max(v.scores[s] for s in rival)
    leaders=[s for s in rival if v.scores[s]==hi]
    old,new=a.args[1],b.args[1]
    x,y=footprint(v,a.args[0]),footprint(v,b.args[0])
    cap=lambda x:max(-1.,min(1.,x))
    return (1.,float(bot.pre_roll),float(v.turn<24),float(hi>=8),
            cap((v.scores[p]-hi)/5),cap(sum(y[s]-x[s] for s in leaders)/2),
            cap((y[p]-x[p])/2),cap((db-da)/2),cap((bot.score(v,b)-bot.score(v,a))/3),
            float(old!=new),float(new in leaders),float(new==(p+1)%4),
            min(4,v.development_sizes[new])/4 if new is not None else 0.,
            cap(((v.hand_sizes[new] if new is not None else 0)-(v.hand_sizes[old] if old is not None else 0))/8),
            min(4,max(v.development_sizes[s] for s in leaders))/4,
            cap((sum(y)-sum(x))/3))

def settings(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:raise ValueError("Invalid robber gate")
    w,f=cfg["weights"],cfg["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(
        type(a) not in (int,float) or not isfinite(a) or abs(a)>10 for a in w
    ) or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Out-of-range robber gate")
    return tuple(w),f

class RobberGateBot(DurationBot):
    def __init__(self,*a,gate,**kw):
        super().__init__(*a,**kw)
        self.gate=gate
        self.gate_info=None

    def choose(self,v):
        self.gate_info=None
        b=super().choose(v)
        if self.duration_info is None:return b
        a,_,_,_=self.duration_info
        if a==b:return a
        x=vector(self,v,self.duration_info)
        w,f=self.gate
        gain=sum(k*z for k,z in zip(w,x))
        selected=gain>f
        self.gate_info=(a,b,selected,gain)
        return b if selected else a

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return RobberGateBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),duration=read(c["robber_duration"]),gate=settings(c["robber_gate"]))
