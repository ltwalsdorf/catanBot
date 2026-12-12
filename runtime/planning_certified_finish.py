"""Search bounded legal, deterministic moves to take a same-turn win."""
from dataclasses import dataclass,replace
from functools import lru_cache

from board import INCIDENT,NEIGHBORS
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from resource_tracker import change
from simulator import Action,COSTS,Game,available_road_sites,bank_rate,bundle,covers,longest_road


@dataclass(frozen=True)
class State:
    buildings:tuple
    roads:tuple
    hand:tuple
    bank:tuple
    points:int
    road_holder:int|None


@lru_cache(maxsize=4096)
def award_after(buildings,roads,holder):
    lengths=[longest_road(buildings,roads,p) for p in range(4)]
    return Game.award(lengths,5,holder)


def initial(v):
    return State(v.buildings,v.roads,v.hand,v.bank,v.scores[v.seat]-2*(v.road_award==v.seat),v.road_award)


def score(state,seat):
    return state.points+2*(state.road_holder==seat)


def steps(state,seat,board,*,bank=True):
    b,r,h=state.buildings,state.roads,state.hand
    if covers(h,COSTS["city"]) and b.count((seat,2))<4:
        yield from (Action("city",(i,)) for i,p in enumerate(b) if p==(seat,1))
    if covers(h,COSTS["settlement"]) and b.count((seat,1))<5:
        yield from (Action("settlement",(i,)) for i,p in enumerate(b) if p is None
                    and all(b[n] is None for n in NEIGHBORS[i]) and any(r[e]==seat for e in INCIDENT[i]))
    if covers(h,COSTS["road"]):
        yield from (Action("road",(i,)) for i in available_road_sites(b,r,seat))
    if bank:
        for i,n in enumerate(h):
            rate=bank_rate(board.ports,b,seat,i)
            if n>=rate:
                yield from (Action("bank",(i,j)) for j,remaining in enumerate(state.bank) if i!=j and remaining)


def advance(state,seat,board,a):
    k=a.kind
    if k=="bank":
        give,take=a.args
        qty=bank_rate(board.ports,state.buildings,seat,give)
        paid,received=bundle([give]*qty),bundle([take])
        return replace(state,hand=change(state.hand,paid,received),bank=change(state.bank,received,paid))
    if k in ("plenty","monopoly"):
        if k=="plenty":
            return replace(state,hand=change(state.hand,take=a.args),bank=change(state.bank,give=a.args))
        r,=a.args
        # Conservation gives the public total, regardless of who holds it.
        take=bundle([r]*max(0,19-state.bank[r]-state.hand[r]))
        return replace(state,hand=change(state.hand,take=take))
    site,=a.args
    b,r,h=state.buildings,state.roads,state.hand
    if k=="road":r=r[:site]+(seat,)+r[site+1:]
    else:b=b[:site]+((seat,1 if k=="settlement" else 2),)+b[site+1:]
    award=state.road_holder if k=="city" else award_after(b,r,state.road_holder)
    return State(b,r,change(h,give=COSTS[k]),change(state.bank,take=COSTS[k]),
                 state.points+(k!="road"),award)


def certificate(v,depth=3,dev=True,budget=215):
    """A truncated search never returns a speculative line; every emitted prefix wins."""
    seat=v.seat
    if v.offer is not None or active_seat(v)!=seat or v.phase not in ("main","roll"):
        return ()
    if dev and Action("knight") in v.actions and v.scores[seat]>=8 and v.army_award!=seat:
        army=list(v.knights_played);army[seat]+=1
        if Game.award(army,3,v.army_award)==seat:
            return (Action("knight"),)
    if v.phase!="main" or v.scores[seat]<7:
        return ()
    start=initial(v)
    kinds=("settlement","city","road","bank")+(("plenty","monopoly") if dev else ())
    actions=[a for a in v.actions if a.kind in kinds]
    actions.sort(key=lambda a:kinds.index(a.kind))
    fringe=[]
    for a in actions:
        after=advance(start,seat,v.board,a)
        if score(after,seat)>=10:
            return (a,)
        fringe.append(((a,),after))
    seen={start}
    spent=0
    for level in range(2,depth+1):
        nxt=[]
        for line,node in fringe:
            # A remaining placement can be worth 3 points only if we do not already hold the award.
            if score(node,seat)+(depth-level+1)+(2 if node.road_holder!=seat else 0)<10:
                continue
            for a in steps(node,seat,v.board,bank=level<depth):
                spent+=1
                if spent>budget:return ()
                after=advance(node,seat,v.board,a)
                if score(after,seat)>=10:
                    return (*line,a)
                if after not in seen and level<depth:
                    seen.add(after)
                    nxt.append(((*line,a),after))
        fringe=nxt
        if not fringe:break
    return ()


def read_finish(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"depth","dev","budget"}:
        raise ValueError("Invalid certified finish checkpoint")
    d,c,n=cfg["depth"],cfg["dev"],cfg["budget"]
    if type(d) is not int or not 1<=d<=3 or type(c) is not bool or type(n) is not int or not 50<=n<=500:
        raise ValueError("Invalid certified finish limits")
    return d,c,n


class CertifiedFinishBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,finish):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.finish=finish
        self.cert_turn=None
        self.cert_queue=()
        self.last_certificate=()

    def choose(self,v):
        self.last_certificate=()
        if (self.cert_queue and v.turn==self.cert_turn and v.offer is None and
            active_seat(v)==v.seat and self.cert_queue[0] in v.actions):
            a,*rest=self.cert_queue
            self.cert_queue=tuple(rest)
            return a
        self.cert_queue=()
        line=certificate(v,*self.finish)
        if line:
            self.cert_turn=v.turn
            self.last_certificate=line
            first,*rest=line
            self.cert_queue=tuple(rest)
            return first
        return super().choose(v)


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-certified-finish-v1":
        return older(seed,seat,cfg)
    return CertifiedFinishBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                              read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                              read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                              read_defense(cfg["trade_defense"]),read_finish(cfg["certified_finish"]))
