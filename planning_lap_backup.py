"""A compact action-value residual with a next-own-turn training target."""
from math import isfinite
from planning_certified_finish import initial,advance
from planning_dense_residual import eligible
from planning_dense_value import DIM,KINDS,candidates,sigmoid,state_vector
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-lap-backup-v1"
FEATURES=DIM+len(KINDS)*2+4

def vector(v,x,y,anchor,alt,gap):
    return (1.,gap,x[1],x[3],*(v-u for u,v in zip(x,y)),
            *(float(anchor==k) for k in KINDS),*(float(alt==k) for k in KINDS))

def options(bot,v,a):
    root=initial(v)
    opts=candidates(bot,v,a)
    if not opts:return ()
    x=state_vector(v,advance(root,v.seat,v.board,a))
    return tuple((b,vector(v,x,state_vector(v,advance(root,v.seat,v.board,b)),a.kind,b.kind,gap))
                 for gap,b in opts)

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor"}:raise ValueError("Invalid lap backup model")
    w,f=raw["weights"],raw["floor"]
    if (not isinstance(w,list) or len(w)!=FEATURES or any(type(i) not in (int,float) or not isfinite(i) or abs(i)>100 for i in w)
        or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.3):
        raise ValueError("Invalid lap backup weights")
    return tuple(w),f

def rating(weights,x):
    return sum(a*b for a,b in zip(weights,x))+.018*min(0.,x[1])

class LapBackupBot(WinningOfferBot):
    def __init__(self,*args,offer,backup):
        super().__init__(*args,offer=offer)
        self.backup=backup
        self.backup_turn=None
        self.backup_info=None

    def choose(self,v):
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.backup_info=None
        if self.backup_turn==v.turn or not eligible(self,v,a,lock):return a
        opts=options(self,v,a)
        if not opts:return a
        w,floor=self.backup
        rv,proposal=max(((rating(w,x),b) for b,x in opts),key=lambda r:r[0])
        b=proposal if rv>floor else a
        if b!=a:self.backup_turn=v.turn
        self.backup_info=(a,b,rv,len(opts))
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return LapBackupBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),backup=configure(cfg["lap_backup"]))
