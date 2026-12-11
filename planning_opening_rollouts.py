"""Rerank legal starting sites using learned paired continuation returns."""
from functools import lru_cache
from math import isfinite

from board import NEIGHBORS
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot, policy as older_policy, read_monopoly
from planning_snake import ALL, BLOCK, board_features, pair_value, project, read_snake
from planning_v2 import parameters
from simulator import SETUP


KEYS=("pips","wood","brick","wool","wheat","ore","pair_pips","coverage","economy",
      "roads","city","port","launch","spread","open_third","third_pips","rival_pressure")
FEATURES=tuple(f"{stage}:{key}" for stage in ("first","second") for key in KEYS)
ZERO=(0.,)*len(KEYS)
TWO_AWAY=tuple(tuple(sorted({w for u in ns for w in NEIGHBORS[u] if w!=i}))
               for i,ns in enumerate(NEIGHBORS))


@lru_cache(maxsize=8192)
def build_context(board,buildings,seat,snake):
    p=board_features(board)
    mask=ALL
    owners=[None]*4
    rivals=[0]*5
    for i,b in enumerate(buildings):
        if b:
            mask&=~BLOCK[i]
            if owners[b[0]] is None:
                owners[b[0]]=i
            if b[0]!=seat:
                for r,x in enumerate(p[i][0]):
                    rivals[r]+=x
    unpicked=sum(b is not None for b in buildings)
    options={v for v in range(len(BLOCK)) if mask&(1<<v)}
    seq=SETUP[unpicked+1:]
    anchor=owners[seat]
    remaining=seq[:seq.index(seat)] if anchor is None and seat in seq else ()
    result={}
    for a in sorted(options):
        pair_mask=mask&~BLOCK[a]
        if anchor is None:
            own=owners.copy()
            own[seat]=a
            after,_=project(p,pair_mask,own,remaining,0)
            best=max((v for v in range(len(BLOCK)) if after&(1<<v)),key=lambda t:pair_value(p,a,t,snake),default=a)
            first,second=a,best
            pair_mask=after&~BLOCK[second]
        else:
            first,second=anchor,a
        row,_,_=p[a]
        x,xn,xports=p[first]
        y,yn,yports=p[second]
        combined=tuple(a+b for a,b in zip(x,y))
        wood,brick,wool,wheat,ore=combined
        routes=[v for v in set(TWO_AWAY[first])|set(TWO_AWAY[second]) if pair_mask&(1<<v)]
        ports=max((sum(combined)/27 if k is None else combined[k]/10 for k in (*xports,*yports)),default=0.)
        dups=sum((6-abs(7-n))*max(0,b+c-1) for n,(b,c) in enumerate(zip(xn,yn)) if n)
        balance=sum(min(a,b) for a,b in zip(row,rivals))/12
        entry=(sum(row)/12,*(k/8 for k in row),sum(combined)/24,
                sum(x>0 for x in combined)/5,min(wool,wheat,ore)/5,min(wood,brick)/5,
                min(wheat/2,ore/3),ports,(sum(n>0 for n in y)+.5*bool(y[0] and y[1]))/3.5,
                dups/12,min(6,len(routes))/6,max((sum(p[t][0])/12 for t in routes),default=0),balance)
        result[a]=entry+ZERO if anchor is None else ZERO+entry
    return result


def features(bot,view,site):
    return build_context(view.board,view.buildings,view.seat,bot.lookahead)[site]


def parse_opening(x):
    if not isinstance(x,dict) or set(x)!={"scale","weights"}:
        raise ValueError("Invalid opening rollout fields")
    w,s=x["weights"],x["scale"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(v) not in (int,float) or not isfinite(v) or abs(v)>5 for v in w):
        raise ValueError("Invalid opening rollout weights")
    if type(s) not in (int,float) or not isfinite(s) or not 0<=s<=50:
        raise ValueError("Invalid opening rollout scale")
    return tuple(w),s


class OpeningRolloutBot(MonopolyBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly,opening):
        super().__init__(seed,seat,base,snake,cards,trade,monopoly)
        self.open_weights,self.open_scale=opening

    def site_value(self,view,site):
        base=super().site_value(view,site)
        if view.phase!="setup_settlement" or not self.open_scale:
            return base
        row=features(self,view,site)
        score=self.open_scale*sum(a*b for a,b in zip(self.open_weights,row))
        return base+max(-3,min(3,score))


def policy(seed,seat,config):
    if config.get("architecture")!="planning-opening-rollouts-v1":
        return older_policy(seed,seat,config)
    return OpeningRolloutBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                             read_cards(config["cards"]),read_counter(config["counteroffer"]),
                             read_monopoly(config["monopoly"]),parse_opening(config["opening_fit"]))
