"""Extend deterministic win proofs through Road Building and later legal card play."""
from dataclasses import dataclass,replace
from itertools import combinations_with_replacement

from planning_cards import read_cards
from planning_certified_finish import (CertifiedFinishBot, advance as ordinary, award_after, certificate as short,
                                       initial, policy as older, score, steps as ordinary_steps)
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from simulator import Action,available_road_sites,bundle,covers

DEV=("roads","plenty","monopoly")
ORDER=("settlement","city","road","roads","plenty","monopoly","bank")


@dataclass(frozen=True)
class Node:
    board_state:object
    dev:tuple
    free:int=0


def actions(node,seat,board,late_cards,last=False):
    s=node.board_state
    if node.free:
        yield from (Action("road",(e,)) for e in available_road_sites(s.buildings,s.roads,seat))
        return
    yield from ordinary_steps(s,seat,board,bank=not last)
    if not late_cards or last:
        return
    if "roads" in node.dev and available_road_sites(s.buildings,s.roads,seat):
        yield Action("roads")
    if "plenty" in node.dev:
        count=min(2,sum(s.bank))
        if count:
            for cards in combinations_with_replacement(range(5),count):
                b=bundle(cards)
                if covers(s.bank,b):yield Action("plenty",b)
    if "monopoly" in node.dev:
        yield from (Action("monopoly",(r,)) for r in range(5) if 19-s.hand[r]-s.bank[r]>0)


def step(node,seat,board,a):
    s=node.board_state
    k=a.kind
    if k=="roads":
        return Node(s,(),2)
    if node.free:
        i,=a.args
        r=s.roads[:i]+(seat,)+s.roads[i+1:]
        award=award_after(s.buildings,r,s.road_holder)
        free=node.free-1 if available_road_sites(s.buildings,r,seat) else 0
        return Node(replace(s,roads=r,road_holder=award),(),free)
    return Node(ordinary(s,seat,board,a),() if k in DEV else node.dev,0)


def certificate(v,depth=4,road_card=True,late_cards=True,budget=360):
    # Preserve all independently audited short routes before adding branch families.
    found=short(v,3,True,220)
    if found or v.phase!="main" or v.offer is not None or active_seat(v)!=v.seat or v.scores[v.seat]<7:
        return found
    seat=v.seat
    kinds=tuple(k for k in DEV if (k!="roads" or road_card) and any(x.kind==k for x in v.actions))
    state=initial(v)
    root=Node(state,kinds)
    candidates=[a for a in v.actions if a.kind in ORDER and (a.kind!="roads" or road_card)]
    candidates.sort(key=lambda a:ORDER.index(a.kind))
    seen={root}
    frontier=[(step(root,seat,v.board,a),(a,)) for a in candidates]
    spent=0
    for level in range(2,depth+1):
        nxt=[]
        for node,line in frontier:
            if score(node.board_state,seat)+(depth-level+1)+(2 if node.board_state.road_holder!=seat else 0)<10:
                continue
            for a in actions(node,seat,v.board,late_cards,level==depth):
                spent+=1
                if spent>budget:return ()
                after=step(node,seat,v.board,a)
                if score(after.board_state,seat)>=10:
                    return (*line,a)
                if after not in seen and level<depth:
                    seen.add(after)
                    nxt.append((after,(*line,a)))
        frontier=nxt
        if not frontier:break
    return ()


def read_ext(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"depth","road_card","late_cards","budget"}:
        raise ValueError("Invalid extended finish config")
    d,r,l,n=cfg["depth"],cfg["road_card"],cfg["late_cards"],cfg["budget"]
    if type(d) is not int or not 3<=d<=5 or type(r) is not bool or type(l) is not bool or type(n) is not int or not 100<=n<=800:
        raise ValueError("Invalid extended finish settings")
    return d,r,l,n


class ExtendedFinishBot(CertifiedFinishBot):
    def choose(self,v):
        self.last_certificate=()
        if (self.cert_queue and v.turn==self.cert_turn and v.offer is None and
            active_seat(v)==v.seat and self.cert_queue[0] in v.actions):
            a,*rest=self.cert_queue
            self.cert_queue=tuple(rest)
            return a
        self.cert_queue=()
        proof=certificate(v,*self.finish)
        if not proof:
            return DefenseBot.choose(self,v)
        self.cert_turn=v.turn
        self.last_certificate=proof
        first,*rest=proof
        self.cert_queue=tuple(rest)
        return first


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-extended-finish-v1":
        return older(seed,seat,cfg)
    return ExtendedFinishBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                             read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                             read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                             read_defense(cfg["trade_defense"]),read_ext(cfg["extended_finish"]))
