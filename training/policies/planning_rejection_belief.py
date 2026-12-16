"""Treat a declined trade as soft evidence, without ruling any hand out."""
from functools import lru_cache
from math import exp, fsum, isfinite
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import ResourceTracker,change
from simulator import COSTS,covers

ARCH="planning-rejection-belief-v1"
FEATURES=("bias","affordable","net_gain","affordable_net_gain","missing",
          "build_progress","surrender_surplus","hand_size","clean_swap")

@lru_cache(maxsize=32768)
def features(hand,give,take):
    # give/take from the quote maker's view. Hypothetical after-hand exists only
    # if the listener can meet the original terms.
    missing=sum(max(0,n-h) for h,n in zip(hand,take))
    ready=not missing
    net=(sum(give)-sum(take))/3.
    def progress(h):
        return max(1/(1+sum(max(0,c-n) for c,n in zip(COSTS[k],h)))**2
                   for k in ("city","settlement","buy","road"))
    after=change(hand,take,give) if ready else hand
    return (1.,float(ready),net,ready*net,min(4,missing)/4.,
            progress(after)-progress(hand) if ready else 0.,
            (sum(min(t,max(0,h-1)) for h,t in zip(hand,take))/3. if ready else 0.),
            min(sum(hand),16)/16.,float(sum(take)==sum(give)==1))

@lru_cache(maxsize=32768)
def likelihood(hand,give,take,weights):
    logit=sum(w*x for w,x in zip(weights,features(hand,give,take)))
    # A refusal never implies a card is missing, even for trained bots.
    return .08+.84/(1+exp(-logit))

def configure(d):
    if not isinstance(d,dict) or set(d)!={"strength","weights"}:
        raise ValueError("Invalid rejection-belief fields")
    s=d["strength"];w=d["weights"]
    if (type(s) not in (int,float) or not isfinite(s) or not 0<=s<=1 or
            not isinstance(w,list) or len(w)!=len(FEATURES) or any(
            type(x) not in (int,float) or not isfinite(x) or abs(x)>24 for x in w)):
        raise ValueError("Invalid rejection-belief coefficients")
    return s,tuple(w)

class RejectionTracker(ResourceTracker):
    def __init__(self,seat,strength,weights):
        super().__init__(seat)
        self.strength,self.weights=strength,weights
        self.pending=None
        self.rejections=0
        self.informative_rejections=0
        self.shift_mass=0.

    def update(self,v):
        # In both native Play and training, only this seat's observation is
        # supplied. No access to the responding player's private cards.
        super().update(v)
        for e in v.events:
            if e.kind in ("offer","counter"):
                self.pending=e.data[0]
            elif e.kind in ("turn","trade","cancel","accept","win"):
                self.pending=None
            elif e.kind=="reject" and self.pending is not None:
                who=e.data[0];q=self.pending
                if who in (self.seat,q.maker) or not self.strength:continue
                self.rejections+=1
                if len(self._weights)<2:continue
                new={h:p*likelihood(h[who],q.give,q.take,self.weights)**self.strength
                     for h,p in self._weights.items()}
                total=fsum(new.values())
                posterior={h:p/total for h,p in new.items()}
                delta=.5*fsum(abs(p-self._weights[h]) for h,p in posterior.items())
                self.informative_rejections+=delta>1e-8
                self.shift_mass+=delta
                self._weights=posterior

class RejectionBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,rejection_belief):
        super().__init__(seed,seat,*args,offer=offer)
        self.tracker=RejectionTracker(seat,*rejection_belief)

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RejectionBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),rejection_belief=configure(cfg["rejection_belief"]))
