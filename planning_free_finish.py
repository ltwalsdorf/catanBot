"""Find exact same-turn wins from live Road Building placements."""
from dataclasses import replace
from heapq import heappop,heappush
from itertools import count

from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_certified_finish import initial,score
from planning_extended_finish import Node,DEV,ORDER,actions,step
from planning_trade_defense import active_seat
from simulator import Action,COSTS,longest_road
from weighted_bot import build_deficit


def route(v,remaining,max_depth,budget,focus):
    seat=v.seat
    if (v.offer is not None or active_seat(v)!=seat or v.scores[seat]<7 or
        (v.phase,remaining) not in (("free_road",1),("free_road",2),("main",0))):
        return ()
    free=remaining>0
    kinds=() if free else tuple(k for k in DEV if any(a.kind==k for a in v.actions))
    root=Node(initial(v),kinds,remaining)
    front=[]; ties=count(); best={root:0}; expanded=0
    costs=(COSTS["city"],COSTS["settlement"],COSTS["road"])
    def enqueue(node,line):
        s=node.board_state
        needed=10-score(s,seat)
        length=len(line)
        if length>=max_depth or needed>max_depth-length+2*(s.road_holder!=seat):
            return
        if node in best and best[node]<=length:return
        best[node]=length
        road=0 if not focus or s.road_holder==seat else min(7,longest_road(s.buildings,s.roads,seat))
        supply=min(build_deficit(s.hand,c) for c in costs)
        priority=length+focus*(.64*needed+.16*supply-.10*road-.12*node.free)
        heappush(front,(priority,next(ties),node,line))
    choices=tuple(a for a in v.actions if a.kind in (("road","skip") if free else ORDER))
    for a in choices:
        expanded+=1
        if expanded>budget:return ()
        after=replace(root,free=0) if a.kind=="skip" else step(root,seat,v.board,a)
        if score(after.board_state,seat)>=10:return (a,)
        enqueue(after,(a,))
    while front:
        _,_,node,line=heappop(front)
        if best[node]!=len(line):continue
        for a in actions(node,seat,v.board,True,len(line)+1==max_depth):
            expanded+=1
            if expanded>budget:return ()
            after=step(node,seat,v.board,a)
            path=(*line,a)
            if score(after.board_state,seat)>=10:return path
            enqueue(after,path)
    return ()


def read_free(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"extend","budget","focus"}:
        raise ValueError("Invalid free-road finish options")
    ext,b,f=cfg["extend"],cfg["budget"],cfg["focus"]
    if type(ext) is not bool or type(b) is not int or not 180<=b<=650 or type(f) is not int or not 0<=f<=3:
        raise ValueError("Invalid free-road finish limits")
    return ext,b,f


class FreeFinishBot(WinningOfferBot):
    def __init__(self,*args,offer,free_finish):
        super().__init__(*args,offer=offer)
        self.extend,self.budget,self.focus=free_finish
        self.free_remaining=0
        self.last_free_line=()

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="development" and e.data==(v.seat,"roads"):
                self.free_remaining=2
            elif e.kind=="build" and e.data[:2]==(v.seat,"road") and not any(e.data[-1]):
                self.free_remaining=max(0,self.free_remaining-1)
            elif e.kind in ("turn","win"):
                self.free_remaining=0

    def choose(self,v):
        self.last_free_line=()
        queued=bool(self.cert_queue and v.turn==self.cert_turn and self.cert_queue[0] in v.actions)
        last=self.last_offer
        original=super().choose(v)
        if queued or self.last_certificate or active_seat(v)!=v.seat or v.offer is not None:
            return original
        if v.phase=="free_road" and self.free_remaining:
            line=route(v,self.free_remaining,5,self.budget,self.focus)
        elif self.extend and v.phase=="main" and v.scores[v.seat]>=8 and not self.last_winning_quote:
            line=route(v,0,5,self.budget,self.focus)
        else:
            return original
        if not line or (len(line)==1 and line[0]==original):
            return original
        self.last_offer=last
        self.last_free_line=self.last_certificate=line
        self.cert_turn=v.turn
        self.cert_queue=line[1:]
        return line[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-free-finish-v1":
        return older(seed,seat,cfg)
    return FreeFinishBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                         read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                         read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                         read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
                         offer=read_offer(cfg["winning_offer"]),free_finish=read_free(cfg["free_finish"]))
