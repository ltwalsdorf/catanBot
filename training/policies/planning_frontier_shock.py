"""Rerank a paid road by how much settlement access survives one rival settlement."""
from math import isfinite

from board import INCIDENT, NEIGHBORS, settlement_site_open
from planning_winning_offer import (WinningOfferBot, policy as previous, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH="planning-frontier-shock-v1"


def settings(cfg):
    mode,w=cfg["joint"],cfg["weight"]
    if type(mode) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=12:
        raise ValueError("Invalid frontier shock settings")
    return mode,w


def portfolio(sites):
    top=sorted(sites,reverse=True)[:2]
    return sum(x*c for x,c in zip(top,(1.,.33)))


def resilience(vals, shocks, joint):
    """Worst legal single rival placement, not a union of separate turns."""
    v=portfolio(vals.values())
    for cut in shocks:
        hit=set(vals).intersection(cut)
        if joint:
            v=min(v,portfolio(x for s,x in vals.items() if s not in hit))
        else:
            for site in hit:
                v=min(v,portfolio(x for s,x in vals.items() if s!=site))
    return v


class FrontierShockBot(WinningOfferBot):
    def __init__(self,*args,offer,frontier_shock):
        super().__init__(*args,offer=offer)
        self.frontier_shock=frontier_shock
        self.frontier_info=None

    def choose(self,v):
        self.frontier_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        joint,w=self.frontier_shock
        p=v.seat
        if (not w or locked or self.last_certificate or self.last_winning_quote or
            v.phase!="main" or v.offer is not None or a.kind!="road" or v.scores[p]>=8 or
            v.buildings.count((p,1))>=5 or any(x.kind in ("city","settlement") for x in v.actions)):
            return a
        options=tuple(x for x in v.actions if x.kind=="road")
        if len(options)<2:return a
        b,r=v.buildings,v.roads
        opened={s for s in range(len(b)) if settlement_site_open(b,s)}
        usable={q for q in range(4) if q!=p and b.count((q,1))<5 and v.hand_sizes[q]>=3}
        shocks=tuple({s,*NEIGHBORS[s]} for s in opened if any(r[e] in usable for e in INCIDENT[s]))
        if not shocks:return a
        linked={s for s in opened if any(r[e]==p for e in INCIDENT[s])}
        # Resource reach and positional valuation share the incumbent's public site model.
        values={s:max(0.,self.site_value(v,s))/7 for s in opened}
        def val(move):
            edge=move.args[0]
            vals={s:values[s] for s in opened if s in linked or edge in INCIDENT[s]}
            return resilience(vals,shocks,joint)
        ref=self.score(v,a)
        if ref>=100:return a
        anchor=val(a)
        best,delta=a,.035
        for x in options:
            if x==a:continue
            score=self.score(v,x)
            if score<ref-4 or score>=100:continue
            worth=val(x)-anchor
            d=score-ref+w*worth
            if worth>0 and d>delta:
                best,delta=x,d
        self.frontier_info=(a,best)
        return best


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return FrontierShockBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        frontier_shock=settings(model["frontier_shock"]))
