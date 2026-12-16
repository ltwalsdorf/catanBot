"""Route once per game between two frozen policies using public board geometry."""
from math import isfinite
from board import TOUCHES
from planning_build_horizon import policy as member_policy

ARCH = "planning-board-router-v1"
FEATURES = ("city_supply", "city_cohabitation", "road_supply", "top_site_floor")


def geometry(board):
    pips = tuple(6-abs(n-7) if 2<=n<=12 and n!=7 else 0 for n in board.numbers)
    supply=[0]*5
    for r,p in zip(board.resources,pips):
        if r is not None:supply[r]+=p
    city_pair=[]
    site=[]
    for cells in TOUCHES:
        w=sum(pips[i] for i in cells if board.resources[i]==3)
        o=sum(pips[i] for i in cells if board.resources[i]==4)
        city_pair.append(min(w,o))
        site.append(sum(pips[i] for i in cells))
    return (min(3*supply[3],2*supply[4]),sum(city_pair),
            min(supply[0],supply[1]),sum(sorted(site,reverse=True)[:8]))


def alternate(rule,board):
    x=geometry(board)[FEATURES.index(rule["feature"])]
    return x<=rule["split"] if rule["direction"]=="low" else x>rule["split"]


class BoardRouter:
    def __init__(self,seed,seat,cfg):
        rule=cfg["router"]
        if (rule["feature"] not in FEATURES or rule["direction"] not in ("low","high")
                or type(rule["split"]) not in (int,float) or not isfinite(rule["split"])):
            raise ValueError("Invalid board router")
        members=cfg["members"]
        if [x["architecture"] for x in members]!=["planning-winning-offer-v1","planning-build-horizon-v1"]:
            raise ValueError("Invalid board router members")
        self.members=tuple(member_policy(seed,seat,m) for m in members)
        self.rule=rule.copy()
        self.selected=None

    def observe(self,view):
        if self.selected is None:
            for b in self.members:b.observe(view)
        else:
            self.members[self.selected].observe(view)

    def choose(self,view):
        if self.selected is None:
            self.selected=int(alternate(self.rule,view.board))
        return self.members[self.selected].choose(view)


def policy(seed,seat,cfg):
    if cfg.get("architecture")==ARCH:
        return BoardRouter(seed,seat,cfg)
    return member_policy(seed,seat,cfg)
