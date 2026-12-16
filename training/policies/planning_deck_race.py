"""Balance public deck odds and Largest Army against the cost of delaying builds."""
from collections import Counter
from dataclasses import dataclass, fields
from functools import lru_cache
from math import ceil, comb, isfinite

from planning_cards import read_cards
from planning_snake import read_snake
from planning_snake_cards import SnakeCardBot, policy as older_policy
from planning_v2 import parameters, production
from simulator import COSTS, DECK, SEATS, bank_rate
from weighted_bot import build_deficit, position_build_objectives


@dataclass(frozen=True)
class DeckRace:
    army: float
    point: float
    reserve: float
    utility: float
    horizon: float


def read_race(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(DeckRace)}:
        raise ValueError("Invalid deck-race fields")
    if any(type(y) not in (int,float) or not isfinite(y) or not 0<=y<=8 for y in x.values()):
        raise ValueError("Invalid deck-race weights")
    return DeckRace(**x)


DECK_COUNTS=Counter(DECK)


def unknown_deck(view, used):
    own=Counter(kind for kind,_ in view.development)
    known=used.copy()
    known["knight"]=sum(view.knights_played)
    return {kind:max(0,n-known[kind]-own[kind]) for kind,n in DECK_COUNTS.items()}


@lru_cache(maxsize=4096)
def reach_knights(pool,knights,draws,needed):
    draws=min(draws,pool)
    if needed<=0:
        return 1.
    if needed>min(knights,draws) or pool<=0:
        return 0.
    denom=comb(pool,draws)
    return sum(comb(knights,k)*comb(pool-knights,draws-k)
               for k in range(max(needed,draws-pool+knights),min(knights,draws)+1))/denom


def army_reward(view, unseen, annual, horizon):
    s=view.seat
    count=sum(unseen.values())
    if not count:
        return 0
    kn_prob=unseen["knight"]/count
    played=view.knights_played
    owned=sum(k=="knight" for k,_ in view.development)
    rival=max(played[i]+.6*kn_prob*view.development_sizes[i] for i in SEATS if i!=s)
    hurdle=max(3,ceil(rival+(.01 if view.army_award!=s else 0)))
    gap=hurdle-played[s]-owned
    draws=min(view.development_remaining,max(1,round(1+6*annual+horizon/2)))
    before=reach_knights(count,unseen["knight"],draws-1,gap)
    after=reach_knights(count,unseen["knight"],draws,gap)
    value=after-before
    if view.army_award==s:
        value*=.55
    return value


class DeckRaceBot(SnakeCardBot):
    def __init__(self,seed,seat,base,snake,cards,race):
        super().__init__(seed,seat,base,snake,cards)
        self.race=race
        self.used=Counter()

    def observe(self,view):
        super().observe(view)
        # Simulators and the Play worker deliver one observation per action.
        for event in view.events:
            if event.kind=="development":
                self.used[event.data[1]]+=1

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        p=self.race
        if action.kind!="buy" or not any((p.army,p.point,p.reserve,p.utility)):
            return base
        s=view.seat
        own=view.scores[s]
        unseen=unknown_deck(view,self.used)
        size=sum(unseen.values())
        if not size:
            return base
        vp=unseen["point"]/size
        income=production(view.board,view.buildings,view.robber)[s]
        annual=min(income[2:])
        urgency=max(view.scores[i]+.12*view.development_sizes[i] for i in SEATS if i!=s)
        ball=army_reward(view,unseen,annual,p.horizon)
        # Retain the value of certain points; late VP draws are a shortcut
        # when an opponent is about to finish, not a replacement for a win.
        point=vp*(1+.12*max(0,own-5)+.24*max(0,urgency-7))
        if own==9:
            point+=2.1*vp
        hand2=tuple(a-b for a,b in zip(view.hand,COSTS["buy"]))
        costs=[]
        for kind,w in position_build_objectives(view.buildings,view.roads,s):
            if kind not in ("city","settlement") or w<4:
                continue
            shares=[]
            for r,delta in enumerate(income):
                use=max(0,COSTS[kind][r]-hand2[r])-max(0,COSTS[kind][r]-view.hand[r])
                if use:
                    port=bank_rate(view.board.ports,view.buildings,s,r)
                    shares.append(use*(1/(1+5*delta))*(1+.08*(port-2)))
            deficit=build_deficit(view.hand,COSTS[kind])
            costs.append(sum(shares)/(1+.6*deficit))
        reserve=max(costs,default=0)
        utility=(unseen["roads"]+unseen["plenty"]+unseen["monopoly"])/size
        return base + p.army*5*ball+p.point*point+p.utility*utility-p.reserve*reserve


def policy(seed,seat,config):
    if config.get("architecture")!="planning-deck-race-v1":
        return older_policy(seed,seat,config)
    return DeckRaceBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                       read_cards(config["cards"]),read_race(config["race"]))
