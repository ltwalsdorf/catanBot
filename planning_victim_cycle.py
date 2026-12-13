"""Choose among villages on the same robbed hex using near-term construction."""
from math import isfinite
from planning_robber_pressure import victim_stats
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_v2 import production

ARCH="planning-victim-cycle-v1"
FEATURES=("legacy_margin","victim_points","victim_soon","victim_cards","victim_bought_dev",
          "victim_income","rival_now_affordable","rival_all_point_builds_denied",
          "rival_near_build_denied","own_point_enabled","own_purchase_enabled",
          "rival_denial_pressure","own_near_win_point","victim_next_build_denial",
          "loot_priority","victim_resource_depth")

def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid same-hex victim profile")
    w,f=cfg["weights"],cfg["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or
        any(type(x) not in (int,float) or not isfinite(x) or abs(x)>12 for x in w) or
        type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2):
        raise ValueError("Invalid same-hex victim coefficients")
    return tuple(w),f

def menu(bot,v,a,protected=False):
    if (protected or bot.last_certificate or bot.last_winning_quote or v.phase!="robber" or
        v.seat!=active_seat(v) or a.kind!="robber" or a.args[1] is None):
        return ()
    candidates=[b for b in v.actions if b.kind=="robber" and b!=a and
                b.args[0]==a.args[0] and b.args[1] is not None]
    if not candidates:return ()
    rates=production(v.board,v.buildings,a.args[0])
    expected=getattr(bot,"_expected")
    def x(b):
        q=b.args[1]; p=v.seat
        denial,unready,ours,dev,near=victim_stats(bot,v,q)
        dist=(q-p)%4
        urgency=(4-dist)/3
        points=v.scores[q]/9
        mass=expected(q)
        size=v.hand_sizes[q]
        loot=sum(min(1.,m/max(1,size))/(1+v.hand[k]+1.6*rates[p][k]) for k,m in enumerate(mass))
        short=sum(near[k]*min(1.,max(0.,m)/max(1,size)) for k,m in enumerate(mass))
        return (bot.score(v,b)/8,points,urgency,size/10,v.development_sizes[q]/5,
                sum(rates[q])/2,1-unready,denial,short,ours,dev,points*denial,
                (v.scores[p]/9)**2*ours,denial*urgency,loot,max(mass,default=0)/max(size,1))
    x0=x(a)
    return tuple((b,tuple(l-r for l,r in zip(x(b),x0))) for b in candidates)

class VictimCycleBot(WinningOfferBot):
    def __init__(self,*args,offer,victim_cycle):
        super().__init__(*args,offer=offer)
        self.victim_cycle=victim_cycle
        self.last_victim_cycle=()
        self.shadow_off=False

    def choose(self,v):
        self.last_victim_cycle=()
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        w,f=self.victim_cycle
        if self.shadow_off or not any(w):return a
        cand=menu(self,v,a,lock)
        if not cand:return a
        gain,b=max(((sum(k*x for k,x in zip(w,d)),b) for b,d in cand),key=lambda z:z[0])
        if gain<=f:return a
        self.last_victim_cycle=(a,b,gain)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return VictimCycleBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),victim_cycle=configure(cfg["victim_cycle"]))
