"""Use public paid-point momentum to vary near-term investment urgency."""
from collections import deque
from math import isfinite

from planning_winning_offer import (WinningOfferBot, parameters, policy as previous,
    read_cards, read_commit, read_counter, read_defense, read_monopoly, read_offer,
    read_premium, read_snake)

ARCH="planning-field-velocity-v1"
WINDOW=24
PROFILES={"reserve":(-1.,-.62), "swing":(-.75,.82), "expand":(.78,-.85)}


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"profile","history","scale"}:
        raise ValueError("Invalid velocity configuration")
    p,h,s=raw["profile"],raw["history"],raw["scale"]
    if p not in PROFILES or type(h) is not bool or type(s) not in (int,float) or not isfinite(s) or not 0<=s<=4:
        raise ValueError("Invalid velocity weights")
    return p,h,s


class PublicPace:
    def __init__(self):
        self.turn=0
        self.events=deque()

    def update(self, events):
        for e in events:
            if e.kind=="turn":
                self.turn+=1
            elif e.kind=="build" and e.data[1] in ("city","settlement") and any(e.data[-1]):
                self.events.append((self.turn,e.data[0]))
        while self.events and self.events[0][0]<=self.turn-WINDOW:
            self.events.popleft()

    def counts(self):
        n=[0]*4
        for _,seat in self.events:
            n[seat]+=1
        return n


def pressure(scores,recent,focal,use_history):
    """Relative expected position, on the same bounded scale as the score control."""
    counts=[0]*4 if not use_history else recent
    ours=scores[focal]
    catch=max(scores[p]-ours+.55*(counts[p]-counts[focal]) for p in range(4) if p!=focal)
    leader=max(scores[p]+.55*counts[p] for p in range(4) if p!=focal)
    return max(-1.,min(1.,.24*catch+.14*(leader-6)))


class FieldVelocityBot(WinningOfferBot):
    def __init__(self,*args,offer,field_velocity):
        super().__init__(*args,offer=offer)
        self.field_velocity=field_velocity
        self.pace=PublicPace()
        self.velocity_scores=0
        self._velocity_view=None
        self._pressure=0.

    def observe(self,v):
        super().observe(v)
        self.pace.update(v.events)

    def choose(self,v):
        self._velocity_view=None
        try:
            return super().choose(v)
        finally:
            self._velocity_view=None

    def score(self,v,a,road_lengths=None):
        b=super().score(v,a,road_lengths)
        profile,history,scale=self.field_velocity
        if (b>=100 or not scale or a.kind not in ("road","buy") or v.phase!="main" or
                v.offer is not None or v.turn<12 or not 3<=v.scores[v.seat]<=7):
            return b
        if self._velocity_view is not v:
            self._velocity_view=v
            self._pressure=pressure(v.scores,self.pace.counts(),v.seat,history)
        self.velocity_scores+=1
        return b+scale*self._pressure*PROFILES[profile][a.kind=="buy"]


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:
        return previous(seed,seat,model)
    return FieldVelocityBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        field_velocity=settings(model["field_velocity"]))
