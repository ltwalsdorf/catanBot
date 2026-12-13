"""Certify finishes from an accepted trade or a Knight with a no-steal robber move."""
from dataclasses import replace
from itertools import combinations_with_replacement

from board import TILES
from planning_cards import read_cards
from planning_certified_finish import initial,steps
from planning_counteroffer import read_counter
from planning_extended_finish import ExtendedFinishBot,certificate as extended,policy as older
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from resource_tracker import change
from simulator import Action,Game,available_road_sites,bundle,covers


def rebuilt(v,played):
    """Legal deterministic successors after an actual trade or victimless robber."""
    state=initial(v)
    a=list(steps(state,v.seat,v.board))
    if not played:
        may={k for k,t in v.development if t<v.turn}
        if "knight" in may:a.append(Action("knight"))
        if "monopoly" in may:a.extend(Action("monopoly",(r,)) for r in range(5))
        if "roads" in may and available_road_sites(v.buildings,v.roads,v.seat):a.append(Action("roads"))
        if "plenty" in may:
            n=min(2,sum(v.bank))
            if n:
                for combo in combinations_with_replacement(range(5),n):
                    b=bundle(combo)
                    if covers(v.bank,b):a.append(Action("plenty",b))
    return replace(v,actions=tuple(a))


def after_offer(v,action,played):
    if v.offer is None or action not in v.actions or v.phase!="main" or active_seat(v)!=v.seat:
        return None
    if not any(a.kind=="cancel" for a in v.actions):
        return None
    o=v.offer
    if action.kind=="confirm":
        if v.seat==o.maker:
            give,take,rival=o.give,o.take,o.target
        elif v.seat==o.target:
            give,take,rival=o.take,o.give,o.maker
        else:
            return None
        if not covers(v.hand,give):
            return None
        hand=change(v.hand,give,take);n=list(v.hand_sizes)
        n[v.seat]=sum(hand);n[rival]+=sum(give)-sum(take)
        v=replace(v,hand=hand,hand_sizes=tuple(n))
    elif action.kind!="cancel":
        return None
    return rebuilt(replace(v,offer=None),played)


def no_steal_knight(v,depth,budget):
    s=v.seat
    if v.phase!="main" or v.offer is not None or v.army_award==s or Action("knight") not in v.actions:
        return ()
    if v.scores[s]<6:
        return ()
    counts=list(v.knights_played);counts[s]+=1
    if Game.award(counts,3,v.army_award)!=s:
        return ()
    scores=list(v.scores);scores[s]+=2
    if scores[s]>=10:
        return (Action("knight"),)
    # The pinned engine allows None exactly when nobody eligible on that tile has a card.
    empty=next((tile for tile,corners in enumerate(TILES) if tile!=v.robber and not any(
        v.buildings[i] is not None and (p:=v.buildings[i][0])!=s and v.hand_sizes[p]>0 for i in corners)),None)
    if empty is None:
        return ()
    after=rebuilt(replace(v,knights_played=tuple(counts),scores=tuple(scores),army_award=s,robber=empty),True)
    suffix=extended(after,depth,True,False,budget)
    return (Action("knight"),Action("robber",(empty,None)),*suffix) if suffix else ()


def proof(v,trade,knight,deep,budget,played=True):
    if active_seat(v)!=v.seat:
        return ()
    if v.offer is not None:
        if not trade or v.phase!="main" or v.scores[v.seat]<7:
            return ()
        lines=[]
        for a in (Action("confirm"),Action("cancel")):
            next_v=after_offer(v,a,played)
            if next_v is None:
                continue
            path=extended(next_v,4,True,True,budget)
            if not path and knight and not played:
                path=no_steal_knight(next_v,3,budget)
            if path:lines.append((a,*path))
        # If both lines win, prefer the one with fewer committed actions.
        return min(lines,key=len,default=())
    original=extended(v,4,True,False,420)
    if original:
        return original
    if knight:
        line=no_steal_knight(v,3,budget)
        if line:return line
    if deep and v.scores[v.seat]>=8 and sum(v.hand)>=7:
        return extended(v,5,True,True,budget)
    return ()


def read_commit(c):
    if not isinstance(c,dict) or set(c)!={"trade","knight","deep","budget"}:
        raise ValueError("Invalid committed-finish fields")
    tr,k,d,n=(c[x] for x in ("trade","knight","deep","budget"))
    if not all(type(x) is bool for x in (tr,k,d)) or type(n) is not int or not 220<=n<=800:
        raise ValueError("Invalid committed-finish settings")
    return tr,k,d,n


class CommitFinishBot(ExtendedFinishBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,finish):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense,finish)
        self.dev_played=False
        self.dev_history_seen=False

    def observe(self,v):
        super().observe(v)
        # An observer is attached from setup; otherwise decline speculative dev eligibility.
        for event in v.events:
            if event.kind=="build" and event.data[1]=="settlement" and not any(event.data[-1]):
                self.dev_history_seen=True
            if event.kind=="turn":
                self.dev_played=False
            elif event.kind=="development" and event.data[0]==v.seat:
                self.dev_played=True

    def choose(self,v):
        self.last_certificate=()
        if (self.cert_queue and v.turn==self.cert_turn and v.offer is None and
            active_seat(v)==v.seat and self.cert_queue[0] in v.actions):
            a,*rest=self.cert_queue
            self.cert_queue=tuple(rest)
            return a
        self.cert_queue=()
        line=proof(v,*self.finish,played=self.dev_played or not self.dev_history_seen)
        if not line:
            return DefenseBot.choose(self,v)
        self.cert_turn=v.turn
        self.last_certificate=line
        first,*rest=line
        self.cert_queue=tuple(rest)
        return first


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-commit-finish-v1":
        return older(seed,seat,cfg)
    return CommitFinishBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                           read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                           read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                           read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]))
