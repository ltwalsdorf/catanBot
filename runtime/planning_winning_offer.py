"""Propose a bounded legal exchange only if its confirmed outcome certifies a win."""
from dataclasses import replace
from itertools import combinations_with_replacement
from math import isfinite
from planning_commit_finish import (CommitFinishBot, policy as older, rebuilt, read_commit,
                                    read_cards,read_counter,read_defense,read_monopoly,read_premium,
                                    read_snake,parameters)
from planning_extended_finish import certificate
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from resource_tracker import change
from simulator import Action,COSTS,bundle,covers
from weighted_bot import build_deficit

BUNDLES={n:tuple(bundle(r) for r in combinations_with_replacement(range(5),n)) for n in (1,2,3)}


def search(bot,v,max_pay,min_close,played,limit=24):
    seat=v.seat
    if (v.phase!="main" or v.offer is not None or active_seat(v)!=seat or
            v.scores[seat] not in (8,9) or Action("offer") not in v.actions):
        return ()
    hands={p:bot.beliefs(p) for p in range(4) if p!=seat and v.hand_sizes[p]}
    goals={p:tuple(COSTS[k] for k in possible_builds(v,p) if k in ("city","settlement")) for p in hands}
    if not hands:
        return ()
    own_goals=tuple(COSTS[k] for k in possible_builds(v,seat) if k in ("city","settlement"))
    funded=[g for n in range(1,max_pay+1) for g in BUNDLES[n] if covers(v.hand,g)]
    # Evaluate the opponent using only the highest-mass posterior hands. Omitted mass
    # reduces the estimated closure probability; never renormalize it away.
    spectra={p:(sorted(d.items(),key=lambda t:-t[1])[:32],sum(d.values())) for p,d in hands.items()}
    proposals=[]
    for give in funded:
        for take in (b for n in (1,2,3) if n==1 or sum(give)==1 for b in BUNDLES[n]):
            if any(x and y for x,y in zip(give,take)):
                continue
            h=change(v.hand,give,take)
            if sum(h)<2 and played:
                continue
            closeness=min((build_deficit(h,c) for c in own_goals),default=2)
            for p,(posterior,total) in spectra.items():
                if not total or sum(take)>v.hand_sizes[p]:
                    continue
                mass=0.
                delta=sum(give)-sum(take)
                for rh,w in posterior:
                    if not covers(rh,take):continue
                    new=change(rh,take,give)
                    imp=max((build_deficit(rh,c)-build_deficit(new,c) for c in goals[p]),default=0)
                    # This is only a ranking heuristic, not a claim of acceptance.
                    mass+=w*min(.95,max(.04,.37+.19*delta+.18*imp-.022*v.scores[seat]))
                close=mass/total
                if close>=min_close:
                    proposals.append((close + .045*(sum(take)-sum(give)) - .055*closeness,
                                      p,give,take,h,close))
    checked={}
    for _,p,give,take,h,close in sorted(proposals,reverse=True):
        if h not in checked:
            if len(checked)>=limit:return ()
            n=list(v.hand_sizes);n[seat]=sum(h);n[p]+=sum(give)-sum(take)
            w=rebuilt(replace(v,hand=h,hand_sizes=tuple(n)),played)
            checked[h]=certificate(w,4,True,True,420)
        if checked[h]:
            return Action("offer",(p,give,take)),checked[h],close
    return ()


def read_offer(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"max_pay","min_close"}:
        raise ValueError("Invalid winning-offer parameters")
    p,c=cfg["max_pay"],cfg["min_close"]
    if type(p) is not int or p not in (1,2,3) or type(c) not in (int,float) or not isfinite(c) or not .05<=c<=.5:
        raise ValueError("Invalid winning-offer range")
    return p,c


class WinningOfferBot(CommitFinishBot):
    def __init__(self,*args,offer):
        super().__init__(*args)
        self.max_pay,self.min_close=offer

    def choose(self,v):
        before=self.last_offer
        a=super().choose(v)
        self.last_winning_quote=()
        if (before==v.turn or a.kind not in ("end","offer") or self.last_certificate):
            return a
        result=search(self,v,self.max_pay,self.min_close,self.dev_played or not self.dev_history_seen)
        if not result:
            return a
        self.last_winning_quote=result
        self.last_offer=v.turn
        # A hypothetical suffix must NOT enter cert_queue. The confirmation
        # phase recomputes the proof with the actual accepted terms.
        return result[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-winning-offer-v1":
        return older(seed,seat,cfg)
    return WinningOfferBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                           read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                           read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                           read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
                           offer=read_offer(cfg["winning_offer"]))
