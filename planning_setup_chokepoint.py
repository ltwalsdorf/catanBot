"""Choose free opening roads with alternative paths around contestable next edges."""
from math import isfinite

from board import EDGES,INCIDENT,settlement_site_open
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import available_road_sites

ARCH="planning-setup-chokepoint-v1"


def settings(cfg):
    mode,w=cfg["robust"],cfg["weight"]
    if type(mode) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=12:
        raise ValueError("Invalid setup chokepoint settings")
    return mode,w


def placed(roads,p,edge):
    return roads[:edge]+(p,)+roads[edge+1:]


def score_routes(routes,values,claims,robust):
    """Small portfolio of distinct settlement slots; duplicate paths are not new sites."""
    def worth(cut=None):
        vals=sorted((values[s] for s,edges in routes.items()
                     if None in edges or edges.difference((cut,))),reverse=True)
        return sum(w*x for w,x in zip((1.,.30),vals))
    root=worth()
    if not robust or not claims:return root
    return .35*root+.65*min(root,*(worth(e) for e in claims))


def routes_after(b,roads,p,edge,opened):
    """New access directly or via one additional road; exclude baseline access."""
    old={s for s in opened if any(roads[e]==p for e in INCIDENT[s])}
    new=placed(roads,p,edge)
    paths={s:{None} for s in EDGES[edge] if s in opened and s not in old}
    old_next=set(available_road_sites(b,roads,p))
    # During setup the just-built settlement makes the other incident free
    # placements payable later. Remove only paths reachable before this edge
    # at exactly the same depth, not edges in the start settlement's network.
    for e in available_road_sites(b,new,p):
        if e in old_next:continue
        for s in EDGES[e]:
            if s in opened and s not in old:
                paths.setdefault(s,set()).add(e)
    return new,paths


class SetupChokepointBot(WinningOfferBot):
    def __init__(self,*args,offer,setup_chokepoint):
        super().__init__(*args,offer=offer)
        self.setup_chokepoint=setup_chokepoint
        self.setup_info=None

    def choose(self,v):
        self.setup_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        robust,w=self.setup_chokepoint
        if (not w or locked or self.last_certificate or self.last_winning_quote or
            v.phase!="setup_road" or a.kind!="road" or len(v.actions)<2):
            return a
        p,b,r=v.seat,v.buildings,v.roads
        opened={s for s in range(len(b)) if settlement_site_open(b,s)}
        # Any structural rival road placement, with no assumptions about
        # face-down inventory or future draft choices.
        rival={e for q in range(4) if q!=p for e in available_road_sites(b,r,q)}
        values={s:max(0.,self.site_value(v,s))/7 for s in opened}
        def evaluate(x):
            _,routes=routes_after(b,r,p,x.args[0],opened)
            # A site reached directly counts more than one that still needs a road.
            quality={s:values[s]*(1. if None in q else .76) for s,q in routes.items()}
            return score_routes(routes,quality,rival,robust)
        base=self.score(v,a)
        root=evaluate(a)
        best,d=a,.03
        for x in v.actions:
            if x==a or x.kind!="road":continue
            score=self.score(v,x)
            if score<base-2.:continue
            change=evaluate(x)-root
            if change>0 and score-base+w*change>d:
                best,d=x,score-base+w*change
        self.setup_info=(a,best)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return SetupChokepointBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        setup_chokepoint=settings(model["setup_chokepoint"]))
