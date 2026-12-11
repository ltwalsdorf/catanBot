"""Prefer a valuable contested legal settlement while it is still available."""
from math import isfinite
from board import INCIDENT,NEIGHBORS,TOUCHES,settlement_site_open
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from simulator import COSTS,covers

KINDS=("settlement","city","buy","bank","road","end")
FEATURES=("base","settlement","yield","new_resource","new_number","port","tempo",
          "contested","direct_rival_race","adjacent_rival_race","road_cut",
          "blocked_own_site","early_yield","late_contest","beat_buy","beat_city")


def accessible_rivals(view,v):
    """Sites the opponent can already reach, before checking hidden resources."""
    found={}
    for site in (v,*NEIGHBORS[v]):
        if not settlement_site_open(view.buildings,site):
            continue
        for seat in range(4):
            if seat!=view.seat and view.buildings.count((seat,1))<5 and any(
                    view.roads[e]==seat for e in INCIDENT[site]):
                found.setdefault(seat,[]).append(site)
    return found


def claim_probability(bot,view,rival):
    if view.hand_sizes[rival]<3:
        return 0.
    total=ready=near=0.
    for h,p in bot.beliefs(rival).items():
        total+=p
        deficit=sum(max(0,c-n) for c,n in zip(COSTS["settlement"],h))
        ready+=p*(deficit==0)
        near+=p*(deficit==1)
    if not total:
        return 0.
    distance=(rival-view.seat)%4
    return ((ready+.28*near)/total)*(1.0 if distance==1 else .70 if distance==2 else .49)


def context(bot,view):
    legal={a.args[0] for a in view.actions if a.kind=="settlement"}
    threats={v:accessible_rivals(view,v) for v in legal}
    rivals={p for d in threats.values() for p in d}
    # Focal player is active here. A rival acting earlier in the cycle has
    # more time before the next focal main phase to complete the contest.
    likelihood={p:claim_probability(bot,view,p) for p in rivals}
    own=view.seat
    at=production(view.board,view.buildings,view.robber)[own]
    numbers={view.board.numbers[t] for v,b in enumerate(view.buildings) if b is not None and b[0]==own
             for t in TOUCHES[v]}
    return threats,likelihood,at,numbers,legal


def features(bot,view,action,ctx):
    threats,likelihood,rates,numbers,legal=ctx
    kind=action.kind
    raw=bot.score(view,action)
    base=max(-14.,min(14.,raw))/7
    if kind!="settlement":
        return (base,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,float(kind=="buy"),float(kind=="city"))
    v=action.args[0]
    y=new=num=0.
    for t in TOUCHES[v]:
        n=view.board.numbers[t]
        if not n:
            continue
        card=view.board.resources[t]
        p=(6-abs(7-n))/36*(.45 if t==view.robber else 1.)
        y+=p
        new+=p*max(0.,1-rates[card]/.22)
        num+=p*(n not in numbers)
    port=max((min(.9,rates[k]) if k is not None else min(.8,sum(rates)/3)
              for a,b,k in view.board.ports if v in (a,b)),default=0.)
    races=threats[v]
    direct=adj=0.
    for p,locs in races.items():
        prob=likelihood[p]
        vp=view.scores[p]
        weight=(.55+.45*min(1.,vp/8))
        if v in locs:direct+=prob*weight
        if any(s!=v for s in locs):adj+=prob*weight
    road_cut=max((1.0 if view.road_award==p else .45 for p in range(4) if p!=view.seat
                   and sum(view.roads[e]==p for e in INCIDENT[v])>=2),default=0.)
    self_block=sum(w in legal for w in NEIGHBORS[v])/3
    early=max(0.,1-view.turn/75)
    late=max(0.,(max(view.scores)-5)/5)
    return (base,1.,y,new,num,port,early,float(bool(races)),direct,adj,road_cut,self_block,
            y*early,(direct+.5*adj)*late,0.,0.)


def proposals(bot,view,original):
    if view.phase!="main" or view.offer is not None or view.seat!=active_seat(view) or original.kind not in KINDS:
        return []
    if view.scores[view.seat]>=9 or (original.kind=="road" and bot.score(view,original)>=1000):
        return []
    options=[a for a in view.actions if a.kind=="settlement" and a!=original]
    if not options:
        return []
    ctx=context(bot,view)
    x0=features(bot,view,original,ctx)
    ret=[]
    for a in options:
        x=features(bot,view,a,ctx)
        if original.kind!="settlement" and x[7]==0. and x[10]==0.:
            continue
        d=tuple(u-v for u,v in zip(x,x0))
        if d[0]>=-.70:
            ret.append((a,d,x))
    return ret


def read_race(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid settlement race checkpoint")
    w,f=cfg["weights"],cfg["floor"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid settlement race coefficients")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2:
        raise ValueError("Invalid settlement race threshold")
    return tuple(w),f


class SettlementRaceBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,floor):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.settle_weights,self.settle_floor=weights,floor

    def choose(self,view):
        a=super().choose(view)
        nearby=proposals(self,view,a)
        if not nearby:
            return a
        def advantage(row):
            return sum(w*z for w,z in zip(self.settle_weights,row[1]))
        candidate=max(nearby,key=advantage)
        return candidate[0] if advantage(candidate)>self.settle_floor else a


def policy(seed,seat,config):
    if config.get("architecture")!="planning-settlement-race-v1":
        return older(seed,seat,config)
    return SettlementRaceBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                             read_cards(config["cards"]),read_counter(config["counteroffer"]),
                             read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                             read_defense(config["trade_defense"]),*read_race(config["settlement_race"]))
