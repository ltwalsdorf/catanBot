"""Condition the current champion's resource tracker on legal pre-transfer quotes."""
from collections import defaultdict
from math import fsum

from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import ResourceTracker, DETAIL_EVENTS, RESOURCE_EVENTS, RESOURCE_TYPES, event_updates
from simulator import covers

ARCH = "planning-quote-evidence-v1"


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"mode"} or raw["mode"] not in ("offer","both"):
        raise ValueError("Invalid quote evidence settings")
    return raw["mode"]


class QuoteTracker(ResourceTracker):
    def __init__(self,seat,mode):
        super().__init__(seat)
        self.mode=mode
        self.pending=None
        self.informative_offer=0
        self.informative_accept=0

    def update(self,observation):
        if observation.seat!=self.seat:
            raise ValueError("Observation belongs to a different seat")
        weights=self._weights
        events=observation.events
        for i,e in enumerate(events):
            if e.kind in ("offer","counter"):
                self.pending=e.data[0]
                n=len(weights)
                weights={h:p for h,p in weights.items() if covers(h[self.pending.maker],self.pending.give)}
                self.informative_offer+=len(weights)<n
            elif e.kind=="accept" and self.pending is not None and self.mode=="both":
                # The actual seat can differ from the initial target if an
                # earlier responder rejected a broadcast offer.
                actor=e.data[0]
                if actor!=self.pending.maker:
                    n=len(weights)
                    weights={h:p for h,p in weights.items() if covers(h[actor],self.pending.take)}
                    self.informative_accept+=len(weights)<n
            elif e.kind in ("turn","trade","cancel","win"):
                self.pending=None
            if e.kind not in RESOURCE_EVENTS:
                continue
            detail=None
            if e.kind in DETAIL_EVENTS and i+1<len(events) and events[i+1].kind==DETAIL_EVENTS[e.kind]:
                detail=events[i+1]
            next_weights=defaultdict(float)
            for hands,p in weights.items():
                for successor,w in event_updates(hands,e,detail):
                    next_weights[successor]+=p*w
            weights=next_weights
        consistent={h:p for h,p in weights.items() if h[self.seat]==observation.hand
                    and tuple(map(sum,h))==observation.hand_sizes
                    and all(sum(k[r] for k in h)==19-observation.bank[r] for r in RESOURCE_TYPES)}
        total=fsum(consistent.values())
        if not total:
            raise ValueError("No resource hands fit the legal quote observations")
        self._weights={h:p/total for h,p in consistent.items()}


class QuoteEvidenceBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,quote_evidence):
        super().__init__(seed,seat,*args,offer=offer)
        self.tracker=QuoteTracker(seat,quote_evidence)


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return QuoteEvidenceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),quote_evidence=configure(c["quote_evidence"]))
