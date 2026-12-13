"""Price the opportunity cost of spending one of the available development cards."""
from functools import lru_cache
from math import isfinite
from board import TILES
from planning_road_frontier import reachable,append_edge
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,available_road_sites,bank_rate,longest_road
from weighted_bot import build_objectives,build_deficit

ARCH="planning-dev-reserve-v1"
KINDS=("knight","plenty","roads","monopoly")
KEYS=("knight","plenty","roads","monopoly","urgency","portfolio","strict_bank")
FEATURES=("marginal_build_value","same_turn_legal_maritime","own_production_reopened",
          "true_two_edge_frontier","award_distance","near_endgame","competing_held_card")
MATURE=("knight","plenty","roads","monopoly")

def configure(d):
    if not isinstance(d,dict) or set(d)!=set(KEYS):
        raise ValueError("Invalid development reserve fields")
    vals=tuple(d[k] for k in KEYS)
    if (any(type(n) not in (int,float) or not isfinite(n) or not 0<=n<=24 for n in vals[:-1])
            or type(vals[-1]) is not bool):
        raise ValueError("Invalid development reserve coefficients")
    return vals

@lru_cache(maxsize=8192)
def contexts(board,b,r,robber,p):
    return (production(board,b,robber)[p],tuple(bank_rate(board.ports,b,p,k) for k in range(5)))

@lru_cache(maxsize=16384)
def cash_gain(hand,after,options,rates,stock,allow_bank):
    """One own legal maritime exchange, spending only surplus to the goal."""
    ready=potential=.0
    for k,w in options:
        cost=COSTS[k]
        gap=build_deficit(hand,cost)
        rem=build_deficit(after,cost)
        if gap==0:continue
        # Building settlements/cities is more valuable than replacing a spent
        # development card. Road placement cash itself gets the lowest credit.
        value=(1. if k in ("settlement","city") else .42 if k=="buy" else .26)
        potential=max(potential,value*((1+rem)**-1-(1+gap)**-1))
        def bridge(h,g):
            if g!=1 or not allow_bank:return False
            target=next(i for i,(n,c) in enumerate(zip(h,cost)) if n<c)
            return stock[target]>0 and any(h[i]-cost[i]>=rate for i,rate in enumerate(rates) if i!=target)
        baseline=bridge(hand,gap)
        if rem==0:ready=max(ready,value*(.55 if baseline else 1.))
        elif bridge(after,rem) and not baseline:ready=max(ready,.64*value)
    return max(ready,min(.62,1.1*potential))

@lru_cache(maxsize=8192)
def routes(board,b,r,p):
    prev={s for s,d in reachable(b,r,p,0)}
    want=dict(reachable(b,r,p,2))
    # An existing real road supply can be zero or one; reachable tracks it.
    prospect=[(s,d) for s,d in want.items() if s not in prev and d]
    best=max((sum(6-abs(7-board.numbers[t]) for t,corners in enumerate(TILES)
                  if site in corners and board.numbers[t])/12.
              for site,d in prospect),default=0.)
    return len(prospect),best

@lru_cache(maxsize=8192)
def can_claim_road(b,r,p,holder):
    if holder==p:return False
    current=longest_road(b,r,p)
    rival=max(longest_road(b,r,q) for q in range(4) if q!=p)
    target=max(5,rival+1)
    if not 1<=target-current<=min(2,15-r.count(p)):return False
    for e in available_road_sites(b,r,p):
        u=append_edge(r,e,p)
        if longest_road(b,u,p)>=target:return True
        for e2 in available_road_sites(b,u,p):
            if longest_road(b,append_edge(u,e2,p),p)>=target:return True
    return False

@lru_cache(maxsize=8192)
def recovery(board,b,robber,p):
    level=sum(x[1] for i in TILES[robber] if (x:=b[i]) is not None and x[0]==p)
    return level,board.numbers[robber],board.resources[robber]

class DevReserveBot(WinningOfferBot):
    def __init__(self,*args,offer,reserve):
        super().__init__(*args,offer=offer)
        self.reserve=reserve
        self.shadow_off=False
        self.shadow_calls=0
        self.changed_values=0

    def score(self,v,a,road_lengths=None):
        base=super().score(v,a,road_lengths)
        if (self.shadow_off or a.kind not in KINDS or v.phase not in ("main","roll")
            or v.offer is not None or base>=100 or v.scores[v.seat]>=9):
            return base
        k=KINDS.index(a.kind);scale=self.reserve[k]
        if not scale:return base
        p=v.seat
        rates,bankrates=contexts(v.board,v.buildings,v.roads,v.robber,p)
        goals=tuple((x,w) for x,w in build_objectives(v)
                    if (x!="buy" or v.development_remaining) and (x!="settlement" or w>=4))
        offer_bank=self.reserve[-1]
        if a.kind=="knight":
            units,n,card=recovery(v.board,v.buildings,v.robber,p)
            pip=(6-abs(7-n))/36 if n else 0.
            lift=min(.72,units*pip*(2.3 if v.phase=="roll" else 1.35))
            if card is not None and any(v.hand[card]<COSTS[k][card] for k,w in goals):lift*=1.35
            award=self.award_progress(v,v.knights_played,v.knights_played[p]+1,3,v.army_award)
            immediate=min(1.,.26+lift+.17*award)
        elif a.kind=="roads":
            alternatives,best=routes(v.board,v.buildings,v.roads,p)
            gap=build_deficit(v.hand,COSTS["settlement"])
            # More valuable with a place to settle and resources to execute.
            geo=min(.88,best/(1+.38*gap)+.05*min(4,alternatives)) if alternatives else 0.
            race=.38 if can_claim_road(v.buildings,v.roads,p,v.road_award) else 0.
            immediate=min(1.,.10+max(geo,race))
        else:
            if a.kind=="plenty":gain=a.args
            else:
                r=a.args[0];take=19-v.bank[r]-v.hand[r]
                gain=tuple(take if j==r else 0 for j in range(5))
            after=tuple(x+y for x,y in zip(v.hand,gain))
            conversion=cash_gain(v.hand,after,goals,bankrates,v.bank,offer_bank)
            useful=sum(n/(1+3*f) for n,f in zip(gain,rates))
            monopoly_bonus=min(.45,.07*sum(gain)) if a.kind=="monopoly" else 0.
            immediate=min(1.,.14+conversion+.12*useful+monopoly_bonus)
        # Near a possible opponent finish, taking a real benefit now is more
        # important than preserving flexibility for a turn that may not happen.
        lead=max(v.scores)
        emergency=max(0.,lead-6)/3
        mature=[c for c,t in v.development if c in MATURE and t<v.turn]
        competition=len(set(mature)-{a.kind})
        duplicate=max(0,mature.count(a.kind)-1)
        target=.77-self.reserve[4]*.017*emergency
        opportunity=target-immediate+self.reserve[5]*.012*min(2,competition)-.12*min(2,duplicate)
        # Allow better immediate payoffs to move ahead of other legal cards,
        # not only veto weak plays. No adjustment can override terminal proofs.
        d=scale*max(-.32,min(1.,opportunity))
        self.shadow_calls+=1
        self.changed_values+=abs(d)>1e-8
        return base-d

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return DevReserveBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),reserve=configure(cfg["dev_reserve"]))
