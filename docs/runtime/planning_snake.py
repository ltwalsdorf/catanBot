"""Predict the remaining setup draft to choose compatible starting settlements."""
from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite

from board import NEIGHBORS, TOUCHES
from planning_v2 import LearnedPlanningBot, parameters
from simulator import SETUP


@dataclass(frozen=True)
class Snake:
    forecast: float=0
    synergy: float=0
    road: float=0
    city: float=0
    port: float=0
    floor: float=0


def read_snake(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(Snake)}:
        raise ValueError("Invalid starting-draft fields")
    if any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=4 for v in x.values()):
        raise ValueError("Invalid starting-draft weights")
    return Snake(**x)


BLOCK=tuple(sum(1<<j for j in (i,*ns)) for i,ns in enumerate(NEIGHBORS))
ALL=(1<<len(BLOCK))-1


def legal_mask(buildings):
    allowed=ALL
    for i,b in enumerate(buildings):
        if b is not None:
            allowed&=~BLOCK[i]
    return allowed


@lru_cache(maxsize=512)
def board_features(board):
    profiles=[]
    for site,tiles in enumerate(TOUCHES):
        pips=[0]*5
        numbers=[0]*13
        for t in tiles:
            n=board.numbers[t]
            if n:
                w=6-abs(7-n)
                pips[board.resources[t]]+=w
                numbers[n]+=1
        ports=tuple(k for a,b,k in board.ports if site in (a,b))
        profiles.append((tuple(pips),tuple(numbers),ports))
    return tuple(profiles)


@lru_cache(maxsize=16384)
def proxy_order(profiles,owned,style):
    current=profiles[owned][0] if owned is not None else (0,)*5
    def key(site):
        r,d,ports=profiles[site]
        ore_engine=r[4]+.5*r[3]
        road=r[0]+r[1]
        diversity=sum(a and b==0 for a,b in zip(r,current))
        return (.25*sum(r)+(1.15 if style!=1 else .6)*diversity
               +(.14*ore_engine if style==1 else .12*road if style==2 else 0)
               +.10*len(ports),-site)
    return tuple(sorted(range(len(profiles)),key=key,reverse=True))


def project(profiles,allowed,owners,sequence,style):
    current=list(owners)
    steps=[]
    for seat in sequence:
        site=next((v for v in proxy_order(profiles,current[seat],style) if allowed&(1<<v)),None)
        if site is None:
            return allowed,tuple(steps)
        steps.append((seat,site))
        allowed&=~BLOCK[site]
        if current[seat] is None:
            current[seat]=site
    return allowed,tuple(steps)


def pair_value(profiles,first,second,p):
    a,ad,ap=profiles[first];b,bd,bp=profiles[second]
    total=[x+y for x,y in zip(a,b)]
    wood,brick,wool,wheat,ore=total
    resources=sum(x>0 for x in total)
    engine=min(wool,wheat,ore)
    road=min(wood,brick)
    city=min(wheat/2,ore/3)
    concentration=sum(max(0,x+y-1)*(6-abs(7-n)) for n,(x,y) in enumerate(zip(ad,bd)) if n)
    trade=max((sum(total)/28 if k is None else total[k]/8 for k in (*ap,*bp)),default=0)
    launch=sum(v>0 for v in b)+(1 if b[0] and b[1] else 0)*.6
    return (.23*sum(total)+p.synergy*(.66*resources+.16*engine-.10*concentration)
            +p.road*.30*road+p.city*.42*city+p.port*.52*trade+.19*launch)


class SnakePlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,config):
        super().__init__(seed,seat,base)
        self.lookahead=config

    def choose(self,view):
        p=self.lookahead
        if view.phase!="setup_settlement" or not p.forecast:
            return super().choose(view)
        own=view.seat
        n=sum(b is not None for b in view.buildings)
        valid=[a for a in view.actions if a.kind=="settlement"]
        if n>=len(SETUP) or SETUP[n]!=own or not valid:
            return super().choose(view)
        profiles=board_features(view.board)
        occupied=[next((v for v,b in enumerate(view.buildings) if b and b[0]==s),None) for s in range(4)]
        base={a:self.score(view,a)+.001*self.rng.random() for a in valid}
        first=occupied[own]
        if first is not None:
            return max(valid,key=lambda a:base[a]+p.forecast*pair_value(profiles,first,a.args[0],p))
        choices=sorted(valid,key=base.get,reverse=True)[:14]
        rest=SETUP[n+1:]
        intermediate=rest[:rest.index(own)]
        mask=legal_mask(view.buildings)
        def value(a):
            v,=a.args
            allowed=mask&~BLOCK[v]
            paths=[]
            for style in ((0,1,2) if intermediate else (0,)):
                occupied[own]=v
                possible,_=project(profiles,allowed,occupied,intermediate,style)
                paths.append(max((pair_value(profiles,v,t,p) for t in range(len(BLOCK)) if possible&(1<<t)),default=0))
            blended=(sum(paths)/len(paths)+p.floor*min(paths))/(1+p.floor)
            return base[a]+p.forecast*blended
        return max(choices,key=value)


def policy(seed,seat,config):
    base=parameters(config["parameters"])
    if config.get("architecture")=="planning-snake-v1":
        return SnakePlanningBot(seed,seat,base,read_snake(config["snake"]))
    if config.get("architecture")=="planning-v2":
        return LearnedPlanningBot(seed,seat,base)
    raise ValueError("Unsupported planning architecture")
