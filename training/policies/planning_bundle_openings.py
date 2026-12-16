"""Open larger, non-overpaying offers when they complete a concrete build."""
from math import isfinite
from planning_counteroffer import possible_builds
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,BUNDLES,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS,covers
from resource_tracker import change
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-bundle-openings-v1"
KEYS=("scale","min_afford","min_close","risk","allow_buy","premium")
FEATURES=("afford","open_probability_proxy","own_progress","new_city","new_settlement","new_buy",
          "rival_new_city_or_settlement","rival_score","positive_net_cards")

def configure(c):
    if not isinstance(c,dict) or set(c)!=set(KEYS):
        raise ValueError("Invalid bundle-opening model")
    s,a,p,r,b,f=(c[k] for k in KEYS)
    if (any(type(x) not in (int,float) or not isfinite(x) for x in (s,a,p,r))
        or not .1<=s<=4 or not .04<=a<=.9 or not .04<=p<=.9 or not .1<=r<=8
        or type(b) is not bool or type(f) is not bool):
        raise ValueError("Invalid bundle-opening settings")
    return s,a,p,r,b,f

def candidate_bundles(v,goals,allow_buy,premium):
    """We give exactly two; receive two or three. Protect any funded point build."""
    if sum(v.hand)<3 or not goals or any(covers(v.hand,COSTS[k]) for k in goals if k!="buy"):
        return ()
    terms=[]
    receive=BUNDLES[2]+(BUNDLES[3] if premium else ())
    funded=[g for g in BUNDLES[2] if covers(v.hand,g)]
    for take in receive:
        # Disallow cosmetic multi-card bundles: at least two requested cards
        # must address actual deficits in the beneficiary's intended build.
        helps=[k for k in goals if (k!="buy" or allow_buy) and
               sum(min(t,max(0,c-h)) for t,c,h in zip(take,COSTS[k],v.hand))>=2]
        if not helps:continue
        for give in funded:
            if any(x and y for x,y in zip(give,take)):
                continue
            h=change(v.hand,give,take)
            payable=tuple(k for k in helps if covers(h,COSTS[k]))
            if payable:
                terms.append((give,take,h,payable))
    return tuple(terms)

def quotes(bot,v,params):
    scale,min_afford,min_close,risk,allow_buy,premium=params
    seat=v.seat
    own=possible_builds(v,seat)
    goals=own+(("buy",) if allow_buy and v.development_remaining and v.scores[seat]<=5 else ())
    terms=candidate_bundles(v,goals,allow_buy,premium)
    if not terms:return ()
    rows=[]
    own_base=bot.build_progress(v,v.hand)
    income=production(v.board,v.buildings,v.robber)
    for p,stock in enumerate(v.hand_sizes):
        if p==seat or stock<2 or v.scores[p]>=9:continue
        belief=bot.beliefs(p)
        total=sum(belief.values())
        if total<=0:continue
        heads=sorted(belief.items(),key=lambda a:-a[1])[:32]
        opts=position_build_objectives(v.buildings,v.roads,p)
        # Rival game state is estimated, never read from its actual private hand.
        routes=[(k,w) for k,w in opts if k!="buy" or v.development_remaining]
        point=[c for c,w in routes if c in ("city","settlement") and w>=4]
        def progress(h):
            return max((w/(1+build_deficit(h,COSTS[k]))**2 for k,w in routes),default=0.)
        fmt=[(h,w/total,progress(h)) for h,w in heads]
        for give,take,next_h,fits in terms:
            if stock<sum(take):continue
            own_progress=bot.build_progress(v,next_h)-own_base
            if own_progress<=.04:continue
            cart=sum(take)-2
            payable=close=boost=0.
            scarcity=sum((g-t)*max(0.,.26-z) for g,t,z in zip(give,take,income[p]))
            for h,w,legacy in fmt:
                if not covers(h,take):continue
                payable+=w
                new=change(h,take,give)
                ready=any(not covers(h,COSTS[k]) and covers(new,COSTS[k]) for k in point)
                gain=progress(new)-legacy
                # Positive probability in ambiguous states, but be stricter
                # about 2-for-3 or a clear loss of the rival's own progress.
                chance=max(.015,min(.87,.18+.23*gain+.11*scarcity-.12*cart+.09*ready))
                close+=chance*w
                boost+=ready*w
            if payable<min_afford or close<min_close:continue
            vp=v.scores[p]
            if vp>=8 and boost>.06:continue
            value=scale*(close*(own_progress+.18*cart)-risk*boost*max(.07,(vp-3)/6)**2)
            if value<=.042:continue
            f=(payable,close,own_progress,float("city" in fits),float("settlement" in fits),float("buy" in fits),
               boost,vp/10,cart)
            rows.append((value,Action("offer",(p,give,take)),f))
    return tuple(sorted(rows,key=lambda x:-x[0])[:10])

class BundleOpenBot(WinningOfferBot):
    def __init__(self,*args,offer,bundle_openings):
        super().__init__(*args,offer=offer)
        self.bundle_openings=bundle_openings
        self.last_bundle=()
        self.bundle_options={}
        self.exposed=0

    def choose(self,v):
        self.last_bundle=()
        self.bundle_options={}
        a=super().choose(v)
        if not self.last_certificate and not self.last_winning_quote and a in self.bundle_options:
            self.last_bundle=(a,self.bundle_options[a])
        return a

    def offers(self,v):
        yield from super().offers(v)
        if v.phase!="main" or v.offer is not None or v.scores[v.seat]>=8:return
        result=quotes(self,v,self.bundle_openings)
        if result:self.exposed+=1
        for s,a,f in result:
            self.bundle_options[a]=f
            yield s,a

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return BundleOpenBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),bundle_openings=configure(cfg["bundle_openings"]))
