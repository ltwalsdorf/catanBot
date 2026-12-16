"""Veto an ordinary accepted deal when paired continuations favor cancellation."""
from math import isfinite
from planning_counteroffer import possible_builds
from planning_trade_defense import payer_bundles,active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,covers
from weighted_bot import build_deficit

ARCH="planning-trade-commit-value-v1"
YES=Action("confirm")
NO=Action("cancel")
FEATURES=("bias","counter","wallet_delta","own_turn_points","opponent_points","opponent_next",
          "own_point_unlocked","own_point_lost","own_buy_gain","own_deficit_change",
          "rival_point_unlocked","rival_point_lost","rival_buy_gain","rival_deficit_change",
          "rival_lead_unlock","rival_only_help","own_only_help","gain_stock","rival_gain_stock",
          "own_discard_delta","rival_discard_delta","legal_posterior_mass","turn")

def eligible(bot,v,queued=False):
    return (not queued and not bot.last_certificate and not bot.last_winning_quote and
        v.phase=="main" and v.offer is not None and active_seat(v)==v.seat
        and YES in v.actions and NO in v.actions)

def sign(a,b):return int(b)-int(a)

def encode(bot,v):
    who,give,take=payer_bundles(v.offer,v.seat)
    seat=v.seat
    before=v.hand; after=change(before,give,take)
    own,opp=(tuple(COSTS[k] for k in possible_builds(v,p) if k in ("city","settlement"))
             for p in (seat,who))
    def sight(before,after,options):
        if not options:return 0.,0.,0.
        a=min(build_deficit(before,c) for c in options)
        b=min(build_deficit(after,c) for c in options)
        return float(a>0 and b==0),float(a==0 and b>0),(a-b)/4
    unlock,lost,progress=sight(before,after,own)
    buy=sign(covers(before,COSTS["buy"]),covers(after,COSTS["buy"])) if v.development_remaining else 0
    belief=bot.beliefs(who)
    feasible=[(h,p) for h,p in belief.items() if covers(h,take)]
    total=sum(p for _,p in feasible)
    if total<=0:return None
    new=destroyed=dev=benefit=discard=0.
    for h,p in sorted(feasible,key=lambda a:-a[1])[:48]:
        nxt=change(h,take,give)
        good,bad,b=sight(h,nxt,opp)
        new+=p*good;destroyed+=p*bad;benefit+=p*b
        if v.development_remaining:dev+=p*sign(covers(h,COSTS["buy"]),covers(nxt,COSTS["buy"]))
        discard+=p*sign(sum(h)>7,sum(nxt)>7)
    supply=production(v.board,v.buildings,v.robber)
    own_gain=sum((t-g)*max(0.,.30-f) for t,g,f in zip(take,give,supply[seat]))
    opp_gain=sum((g-t)*max(0.,.30-f) for t,g,f in zip(take,give,supply[who]))
    rival_lead=max(0,v.scores[who]-5)/5
    return (1.,float(v.offer.maker!=seat),(sum(take)-sum(give))/3.,v.scores[seat]/10,
            v.scores[who]/10,1-((who-seat)%4-1)/3,unlock,lost,buy,progress,new/total,
            destroyed/total,dev/total,benefit/total,new/total*rival_lead,new/total*(not unlock),
            unlock*(1-new/total),own_gain,opp_gain,sign(sum(before)>7,sum(after)>7),
            discard/total,total,min(1.,v.turn/100))

def configure(data):
    if not isinstance(data,dict) or set(data)!={"weights","floor","mode"}:
        raise ValueError("Invalid accepted trade model")
    w,f,m=(data[k] for k in ("weights","floor","mode"))
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(
        type(x) not in (float,int) or not isfinite(x) or abs(x)>10 for x in w)
        or type(f) not in (float,int) or not isfinite(f) or not 0<=f<=.5
        or m not in ("veto","safe-flip")):
        raise ValueError("Invalid commit-value coefficients")
    return tuple(w),f,m

class CommitValueBot(WinningOfferBot):
    def __init__(self,*args,offer,commit_value):
        super().__init__(*args,offer=offer)
        self.commit_value=commit_value
        self.last_commit_value=()
        self.exposed=0

    def choose(self,v):
        self.last_commit_value=()
        queued=bool(self.cert_queue)
        before=super().choose(v)
        if not eligible(self,v,queued):return before
        data=encode(self,v)
        if data is None:return before
        self.exposed+=1
        weights,floor,mode=self.commit_value
        estimate=sum(a*b for a,b in zip(weights,data))
        after=before
        # Never veto a simple own point without credible rival benefit.
        if before==YES and estimate < -floor and not(data[6] and data[10]<.08):
            after=NO
        elif (before==NO and mode=="safe-flip" and estimate>floor and data[2]>=0
              and data[6] and not data[7] and data[4]<.8 and data[10]<.10):
            after=YES
        if after!=before:self.last_commit_value=(before,after,estimate)
        return after

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return CommitValueBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),commit_value=configure(cfg["trade_commit_value"]))
