"""Aim the first road at a specialized port only with return-draft supply."""
from functools import lru_cache
from math import comb

from board import EDGES, TOUCHES, road_expansion_sites
from planning_first_port_road import FirstPortRoadBot, first_road
from planning_snake import board_features, legal_mask, pair_value, project
from planning_winning_offer import (parameters, policy as older, read_cards, read_commit,
    read_counter, read_defense, read_monopoly, read_offer, read_premium, read_snake)
from simulator import SETUP, bank_rate

ARCH = "planning-port-economy-v1"
PORT_WEIGHT = 2.35
RETURN_WEIGHT = 1.3


def settings(cfg):
    if type(cfg) != dict or set(cfg) != {"mode"} or cfg["mode"] not in ("matched", "forecast", "joint"):
        raise ValueError("Invalid port economy settings")
    return cfg["mode"]


@lru_cache(maxsize=1024)
def spare_pairs(pips, starting):
    """Expected sellable pairs after reserving one card, over eight normal rolls."""
    p = pips / 36
    return sum(max(0, (starting + hits - 1) // 2) * comb(8, hits)
               * p**hits * (1-p)**(8-hits) for hits in range(9))


def economy(v, profiles, anchor, second, target, distance, resource):
    a, b, t = (profiles[i][0] for i in (anchor, second, target))
    # If the second settlement already provides this port, the road adds no rate.
    if resource in profiles[second][2] or b[resource] < 4 or sum(t) < 5:
        return 0.
    if bank_rate(v.board.ports, v.buildings, v.seat, resource) == 2:
        return 0.
    starts = sum(v.board.resources[i] == resource for i in TOUCHES[second])
    # Multiple settlements touching one tile pay more but are correlated. Count
    # each matching tile once, conservatively, for the modeled one-card payouts.
    tiles = set(TOUCHES[anchor]) | set(TOUCHES[second])
    supply = sum(6-abs(7-v.board.numbers[i]) for i in tiles
                 if v.board.numbers[i] and v.board.resources[i] == resource)
    production = [x+y for x,y in zip(a,b)]
    if min(production[:2]) < 2 or min(production) >= 5:
        return 0.
    return min(1.35, spare_pairs(supply, starts)) * (1 if distance == 1 else .48)


def route_value(v, profiles, anchor, second, routes):
    return max((economy(v,profiles,anchor,second,t,d,r)
                for t,d in routes if t != second and second not in NEAR[t]
                for r in profiles[t][2] if r is not None), default=0.)


from board import NEIGHBORS as NEAR


class PortEconomyBot(FirstPortRoadBot):
    def __init__(self,*args,offer,mode):
        super().__init__(*args,offer=offer,first_port_road=(True,1.5))
        self.mode = mode
        self.return_changed = 0

    def choose(self,v):
        a = super().choose(v)
        if self.mode == "matched" or a.kind not in ("road","settlement"):
            return a
        seat = v.seat
        if v.phase not in ("setup_road","setup_settlement"):
            return a
        mine = [i for i,x in enumerate(v.buildings) if x == (seat,1)]
        if len(mine) != 1:
            return a
        anchor = mine[0]
        profiles = board_features(v.board)
        if first_road(v) and a.kind == "road":
            n = sum(x is not None for x in v.buildings)
            rest = SETUP[n:]
            before_return = rest[:rest.index(seat)]
            owners = [next((j for j,x in enumerate(v.buildings) if x and x[0]==s),None)
                      for s in range(4)]
            mask = legal_mask(v.buildings)
            sig = {j: self.score(v, type(a)("settlement",(j,))) +
                   self.lookahead.forecast * pair_value(profiles,anchor,j,self.lookahead)
                   for j in range(len(profiles)) if mask & (1<<j)}
            scenarios = []
            for style in range(3) if before_return else (0,):
                possible,_ = project(profiles,mask,owners,before_return,style)
                choices = [j for j in sig if possible & (1<<j)]
                scenarios.append(sorted(choices,key=lambda j:(-sig[j],j))[:(4 if self.mode=="joint" else 1)])
            values = {}
            for c in v.actions:
                if c.kind != "road":
                    continue
                routes = [(t,d) for t,d in road_expansion_sites(v.buildings,v.roads,seat,c.args[0])
                          if 1 <= d <= 2 and any(r is not None for r in profiles[t][2])]
                values[c] = sum(max((route_value(v,profiles,anchor,j,routes) *
                    (1 if k == 0 else .78) for k,j in enumerate(choices)),default=0.)
                    for choices in scenarios) / len(scenarios)
            self.evaluations += 1
            best = a
            gain = .10
            base = self.score(v,a)
            for c,value in values.items():
                if value <= values[a] or value < .2:
                    continue
                diff = self.score(v,c) - base
                delta = diff + PORT_WEIGHT * (value-values[a])
                if diff >= -2.5 and delta > gain:
                    best,gain = c,delta
            self.edits += best != a
            return best
        if self.mode != "joint" or v.phase != "setup_settlement" or a.kind != "settlement":
            return a
        edge = next((i for i,r in enumerate(v.roads) if r==seat and anchor in EDGES[i]),None)
        if edge is None:
            return a
        # Remove that road before checking paths so the existing first endpoint
        # is treated as the root of this branch, not as a pre-connected exclusion.
        roads = v.roads[:edge]+(None,)+v.roads[edge+1:]
        routes = [(t,d) for t,d in road_expansion_sites(v.buildings,roads,seat,edge)
                  if 1<=d<=2 and any(r is not None for r in profiles[t][2])]
        def ranked(c):
            j=c.args[0]
            baseline=self.score(v,c)+self.lookahead.forecast*pair_value(profiles,anchor,j,self.lookahead)
            return baseline,route_value(v,profiles,anchor,j,routes)
        ref,value=ranked(a)
        best=a
        gain=.10
        for c in v.actions:
            if c.kind!="settlement" or c==a:
                continue
            score,utility=ranked(c)
            if utility<=value or utility<.25 or score<ref-1.25:
                continue
            delta=score-ref+RETURN_WEIGHT*(utility-value)
            if delta>gain:
                best,gain=c,delta
        self.return_changed+=best!=a
        return best


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return PortEconomyBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),mode=settings(c["port_economy"]))
