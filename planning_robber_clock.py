"""Measure how moving the robber delays the next funded build."""
from dataclasses import dataclass,fields
from functools import lru_cache
from math import isfinite

from planning_spend_frontier import draws,horizon,successors
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,read_offer,read_commit,
    parameters,read_cards,read_counter,read_monopoly,read_premium,read_snake,read_defense)
from resource_tracker import change
from simulator import COSTS,bundle,covers
from board import TILES

ONE=tuple(bundle([r]) for r in range(5))


@dataclass(frozen=True)
class RobberClock:
    own:float
    denial:float
    near:float
    base:float
    threshold:float
    breadth:int


def configure(x):
    if not isinstance(x,dict) or set(x)!={f.name for f in fields(RobberClock)}:
        raise ValueError("Invalid robber-clock fields")
    if any(type(y) not in (float,int) or not isfinite(y) or not 0<=y<=12 for y in x.values()):
        raise ValueError("Invalid robber-clock coefficients")
    if type(x["breadth"]) is not int or not 4<=x["breadth"]<=8 or not x["base"]:
        raise ValueError("Invalid robber-clock breadth or base")
    return RobberClock(**x)


@lru_cache(maxsize=32768)
def access(hist,rolls,hand,goals,dev):
    goals=tuple(COSTS[label] for label in goals)
    if not goals and not dev:return 0.,0.
    point=buy=0.
    for h,w in horizon(hist,rolls):
        received=tuple(x+y for x,y in zip(h,hand))
        if any(covers(received,g) for g in goals):point+=w
        if dev and covers(received,COSTS["buy"]):buy+=w
    return point,buy


def placement_options(bot,v,anchor,pre_roll,income_access=None):
    seat=v.seat
    p=bot.robber_clock
    by_tile={}
    for a in v.actions:
        if a.kind=="robber":
            by_tile.setdefault(a.args[0],[]).append((bot.score(v,a),a))
    if len(by_tile)<2:return ()
    ordered=sorted(by_tile,key=lambda tile:(max(y for y,_ in by_tile[tile]),-tile),reverse=True)
    keep={*ordered[:p.breadth],anchor.args[0]}
    if any(v.scores[s]>=7 for s in range(4) if s!=seat):
        threat=max((s for s in range(4) if s!=seat),key=lambda s:(v.scores[s],-(s-seat)%4))
        def exposure(tile):
            n=v.board.numbers[tile]
            return (6-abs(7-n))*sum(b[1] for i in TILES[tile] if (b:=v.buildings[i]) and b[0]==threat) if n else 0
        keep.add(max(by_tile,key=exposure))
    opponents=tuple(s for s in range(4) if s!=seat)
    books={s:bot.beliefs(s) for s in opponents}
    # The omitted posterior mass gets the same neutral value for every tile;
    # never inflate estimates by re-normalizing the top plausible hands.
    samples={s:sorted(books[s].items(),key=lambda x:-x[1])[:6] for s in opponents}
    mass={s:sum(books[s].values()) for s in opponents}
    distribution={s:tuple(sum(w*h[r]/sum(h) for h,w in samples[s] if any(h))/max(1e-9,mass[s])
                          for r in range(5)) for s in opponents}
    goals={s:tuple(k for k,_ in successors(v.board,v.buildings,v.roads,s)) for s in range(4)}
    ahead={s:((s-seat)%4+int(pre_roll) if s!=seat else int(pre_roll)) for s in range(4)}
    d=bool(v.development_remaining)
    def summary(tile,s,hand,rolls):
        h=draws(v.board,v.buildings,v.bank,s,tile)
        if income_access is not None:
            return income_access(v,s,h,rolls,hand,goals[s],d)
        claim,dev=access(h,rolls,hand,goals[s],d)
        return claim,dev
    def own(tile,victim):
        n=ahead[seat]
        def value(h):
            z,o=summary(tile,seat,h,n)
            # Today's point and the following lap's readiness are separate.
            w,q=summary(tile,seat,h,n+4)
            return .72*z+.28*w+.14*(.7*o+.3*q)
        keep=value(v.hand)
        if victim is None:return keep
        return keep+sum(w*(value(change(v.hand,take=ONE[r]))-keep)
                        for r,w in enumerate(distribution[victim]) if w)
    def rival(tile,s,robbed):
        n=ahead[s]
        total=mass[s]
        if not total:return 0.
        value=0.
        for h,w in samples[s]:
            z,o=summary(tile,s,h,n)
            base=z+.12*o
            if robbed and any(h):
                for r,qty in enumerate(h):
                    if not qty:continue
                    q,f=summary(tile,s,change(h,give=ONE[r]),n)
                    base+=qty/sum(h)*((q-z)+.12*(f-o))
            value+=w*base
        return value/total
    # Baseline with last robber location. Differences below therefore also
    # price restoring production on the previously blocked tile.
    now_own=own(v.robber,None)
    now_rival={s:rival(v.robber,s,False) for s in opponents}
    largest=max(v.scores[s] for s in opponents)
    rows=[]
    for tile in sorted(keep):
        no_steal={s:rival(tile,s,False) for s in opponents}
        for baseline,a in by_tile[tile]:
            victim=a.args[1]
            suppress=sum((now_rival[s]-(rival(tile,s,True) if victim==s else no_steal[s]))
                *(.57+.43*max(0.,1.-(largest-v.scores[s])/4)+p.near*max(0.,(v.scores[s]-6)/3))
                for s in opponents)
            home=own(tile,victim)-now_own
            value=p.base*baseline/8.+p.own*home+p.denial*suppress
            rows.append((a,value,home,suppress))
    return tuple(rows)


class RobberClockBot(WinningOfferBot):
    def __init__(self,*args,offer,clock):
        super().__init__(*args,offer=offer)
        self.robber_clock=clock
        self.robber_pre_roll=True
        self.last_robber_clock=()

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="turn":self.robber_pre_roll=True
            elif e.kind=="roll":self.robber_pre_roll=False

    def choose(self,v):
        self.last_robber_clock=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and
                       self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v)
        if (v.phase!="robber" or active_seat(v)!=v.seat or protected or self.last_certificate
                or self.last_winning_quote or a.kind!="robber"):
            return a
        options=placement_options(self,v,a,self.robber_pre_roll)
        if not options:return a
        old=next(score for b,score,_,_ in options if b==a)
        b,score,own,denial=max(options,key=lambda q:(q[1],q[0]==a))
        if score-old<=self.robber_clock.threshold:return a
        self.last_robber_clock=(a,b,score-old,own,denial,self.robber_pre_roll)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-robber-clock-v1":return older(seed,seat,cfg)
    return RobberClockBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),clock=configure(cfg["robber_clock"]))
