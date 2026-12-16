"""Price a legal development purchase using publicly spent cards and private holdings."""
from collections import Counter
from math import isfinite
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import DECK, COSTS, longest_road

ARCH="planning-deck-depletion-v1"
KINDS=("knight","roads","plenty","monopoly","point")
BASE=tuple(DECK.count(k) for k in KINDS)


def settings(cfg):
    if type(cfg) is not dict or set(cfg)!={"public","weight"}:
        raise ValueError("Invalid deck configuration")
    public,w=cfg["public"],cfg["weight"]
    if type(public) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=12:
        raise ValueError("Invalid deck coefficients")
    return public,w


def composition(held,spent,public):
    """Exchangeable residual prior, not an exact conditional probability.

    Hidden rival holdings aren't subtracted, so late predictions are deliberately
    shrunk. A fully accounted-for type has exactly zero possible draws.
    """
    residual=tuple(n-held[k]-(spent[k] if public else 0) for k,n in zip(KINDS,BASE))
    if min(residual)<0 or not sum(residual):
        return None
    total=sum(residual)
    return tuple(n/total for n in residual)


def utilities(v):
    """Use the same marginal values under both estimated deck mixtures."""
    p=v.seat
    played=v.knights_played
    target=max(3,1+max(played[q] for q in range(4) if q!=p))
    own=sum(c=="knight" for c,_ in v.development)
    gap=target-played[p]-own
    knight=.50+.68*(gap==1 and v.army_award!=p)+.30*(gap==2 and v.army_award!=p)-.18*min(2,own)
    length=longest_road(v.buildings,v.roads,p)
    roads=.40+.40*(2<=length<=5 and v.road_award!=p)+.25*(any(a.kind=="road" for a in v.actions))
    # Buying costs a wool/wheat/ore. Rate the marginal cards after those debits.
    after=tuple(n-c for n,c in zip(v.hand,COSTS["buy"]))
    shortages=sorted(sum(max(0,c-n) for n,c in zip(after,COSTS[k]))
                     for k in ("settlement","city"))
    plenty=.43+.29*(1<=shortages[0]<=2)
    outside=tuple(max(0,19-b-n) for b,n in zip(v.bank,v.hand))
    monopoly=.40+.07*min(10,max(outside))
    point=1.18+.26*max(0,v.scores[p]-5)
    return knight,roads,plenty,monopoly,point


class DeckDepletionBot(WinningOfferBot):
    def __init__(self,*args,offer,deck_depletion):
        super().__init__(*args,offer=offer)
        self.deck_depletion=deck_depletion
        self.spent=Counter()
        self.deck_info=None

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="development" and e.viewers is None and e.data[1] in KINDS:
                self.spent[e.data[1]]+=1

    def choose(self,v):
        self.deck_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        p=v.seat
        public,w=self.deck_depletion
        if (not w or lock or self.last_certificate or self.last_winning_quote
            or v.phase!="main" or v.offer is not None or active_seat(v)!=p
            or v.scores[p]>=8 or max(v.scores)>=9 or v.development_remaining>20
            or sum(self.spent.values())<3 or a.kind not in ("road","buy","bank","end")
            or not any(x.kind=="buy" for x in v.actions)
            or any(x.kind in ("city","settlement") for x in v.actions)):
            return a
        held=Counter(c for c,_ in v.development)
        probs=composition(held,self.spent,public)
        if probs is None or composition(held,self.spent,True) is None:return a
        utility=utilities(v)
        # Center against standard deck composition. All arms have identical
        # activation and use identical context, then vary only the counts.
        risk=.65+.35*v.development_remaining/(v.development_remaining+
                                                   sum(v.development_sizes)-len(v.development))
        delta=w*risk*sum((q-n/len(DECK))*u for q,n,u in zip(probs,BASE,utility))
        ref=self.score(v,a)
        if ref>=100:return a
        best,gain=a,.05
        for x in v.actions:
            if x==a or x.kind not in ("road","buy","bank","end"):continue
            if a.kind!="buy" and x.kind!="buy":continue
            base=self.score(v,x)
            if base>=100 or base<ref-2.5:continue
            d=base-ref+delta*((x.kind=="buy")-(a.kind=="buy"))
            if d>gain:
                best,gain=x,d
        self.deck_info=(a,best,round(delta,6),v.development_remaining)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return DeckDepletionBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        deck_depletion=settings(model["deck_depletion"]))
