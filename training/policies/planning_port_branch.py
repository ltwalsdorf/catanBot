"""Hedge the first road against public snake-draft blocking scenarios."""
from board import EDGES, road_expansion_sites
from planning_first_port_road import FirstPortRoadBot, first_road
from planning_snake import board_features, legal_mask, project
from planning_winning_offer import (parameters, policy as older, read_cards, read_commit,
    read_counter, read_defense, read_monopoly, read_offer, read_premium, read_snake)
from simulator import SETUP

ARCH = "planning-port-branch-v1"


def settings(c):
    if type(c) != dict or set(c) != {"mode"} or c["mode"] not in ("matched","mean","floor"):
        raise ValueError("Invalid branch profile")
    return c["mode"]


def futures(v, profiles):
    n = sum(x is not None for x in v.buildings)
    owners = [next((i for i,x in enumerate(v.buildings) if x and x[0]==s),None) for s in range(4)]
    for style in range(3):
        _, draft = project(profiles, legal_mask(v.buildings), owners, SETUP[n:], style)
        b=list(v.buildings)
        for s,j in draft:
            b[j]=(s,1)
        yield tuple(b)


def branch(v, edge, buildings, profiles):
    owned = {r for i,b in enumerate(buildings) if b and b[0]==v.seat for r in profiles[i][2]}
    sites=road_expansion_sites(buildings,v.roads,v.seat,edge)
    coast=inland=0.
    for site,dist in sites:
        if not 1<=dist<=2:
            continue
        pips,_,ports=profiles[site]
        quality=min(1.,sum(pips)/10.)
        if quality<.5:
            continue
        score=quality*(1. if dist==1 else .52)
        if any(r not in owned for r in ports):
            coast=max(coast,score)
        elif not ports:
            inland=max(inland,score)
    # A real viable port remains preferred, but an inland site can salvage a
    # projected bad draft. Only the better destination can be realized first.
    return max(coast,.68*inland)


class PortBranchBot(FirstPortRoadBot):
    def __init__(self,*args,offer,mode):
        super().__init__(*args,offer=offer,first_port_road=(True,1.5))
        self.mode=mode
        self.branch_edits=0

    def choose(self,v):
        a=super().choose(v)
        if self.mode=="matched" or a.kind!="road" or not first_road(v):
            return a
        profiles=board_features(v.board)
        paths=tuple(futures(v,profiles))
        def measure(c):
            xs=[branch(v,c.args[0],b,profiles) for b in paths]
            mean=sum(xs)/len(xs)
            return mean if self.mode=="mean" else .52*mean+.48*min(xs)
        base=self.score(v,a)
        old=measure(a)
        best=a
        gain=.1
        for c in v.actions:
            if c==a or c.kind!="road":
                continue
            value=measure(c)
            diff=self.score(v,c)-base
            delta=diff+2.2*(value-old)
            if value>old+.06 and diff>=-2 and delta>gain:
                best,gain=c,delta
        self.branch_edits+=best!=a
        return best


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:
        return older(seed,seat,c)
    return PortBranchBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),mode=settings(c["port_branch"]))
