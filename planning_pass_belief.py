"""Use a rival's voluntary end turn as soft evidence about payable builds."""
from math import fsum,isfinite

from board import EDGES,INCIDENT,POINTS,settlement_site_open
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import ResourceTracker
from simulator import COSTS,covers

ARCH="planning-pass-belief-v1"


def build_opportunities(buildings,roads,seat):
    kinds=[]
    if 0<buildings.count((seat,1)) and buildings.count((seat,2))<4:
        kinds.append("city")
    if buildings.count((seat,1))<5 and any(
            settlement_site_open(buildings,v) and any(roads[e]==seat for e in INCIDENT[v])
            for v in range(len(buildings))):
        kinds.append("settlement")
    return tuple(kinds)


def adjusted(weights,seat,kinds,discount):
    if not kinds or discount==1. or len(weights)<2:
        return weights,False
    ready={h for h in weights if any(covers(h[seat],COSTS[k]) for k in kinds)}
    if not ready or len(ready)==len(weights):
        return weights,False
    z=fsum(p*(discount if h in ready else 1.) for h,p in weights.items())
    return {h:p*(discount if h in ready else 1.)/z for h,p in weights.items()},True


class PassTracker(ResourceTracker):
    def __init__(self,seat,mode,discount):
        super().__init__(seat)
        self.mode,self.discount=mode,discount
        self.buildings=[None]*len(POINTS)
        self.roads=[None]*len(EDGES)
        self.rolled=None
        self.ends=0
        self.updated=0
        self.last_rival=None

    def update(self,obs):
        super().update(obs)
        self.last_rival=None
        for e in obs.events:
            if e.kind=="build":
                who,kind,site,_=e.data
                if kind=="road":
                    self.roads[site]=who
                else:
                    self.buildings[site]=(who,1 if kind=="settlement" else 2)
            elif e.kind=="roll":
                self.rolled=e.data[0]
            elif e.kind=="turn":
                who,self.rolled=self.rolled,None
                if who is None or who==self.seat or e.data[0]!=(who+1)%4:
                    continue
                kinds=(build_opportunities(self.buildings,self.roads,who) if self.mode=="legal"
                       else ("city","settlement"))
                self.ends+=1
                self._weights,did=adjusted(self._weights,who,kinds,self.discount)
                self.updated+=did
                self.last_rival=who


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"mode","discount"}:
        raise ValueError("Invalid pass-belief fields")
    k,w=raw["mode"],raw["discount"]
    if k not in ("legal","cost") or type(w) not in (int,float) or not isfinite(w) or not .4<=w<=1:
        raise ValueError("Invalid pass-belief likelihood")
    return k,w


class PassBeliefBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,pass_belief):
        super().__init__(seed,seat,*args,offer=offer)
        self.tracker=PassTracker(seat,*pass_belief)


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return PassBeliefBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),pass_belief=configure(c["pass_belief"]))
