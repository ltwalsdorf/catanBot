"""Delay a contested public point only when an affordable hidden purchase competes."""
from hashlib import blake2s
from math import isfinite

from board import TILES
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,covers

ARCH="planning-visible-lead-v1"
BUY=Action("buy")


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"mode","cut","rate"}:
        raise ValueError("Invalid visible lead fields")
    m,c,p=(raw[k] for k in ("mode","cut","rate"))
    if (m not in ("state","hidden","public","sham") or
        any(type(x) not in (int,float) or not isfinite(x) for x in (c,p)) or
        not 0<=c<=40 or not 0<=p<=1):
        raise ValueError("Invalid visible lead setting")
    return m,c,p


def pressure(v,a,protected=False):
    p=v.seat
    if (protected or a.kind not in ("settlement","city") or a not in v.actions or
        BUY not in v.actions or v.phase!="main" or active_seat(v)!=p or v.offer is not None or
        max(v.scores)>=8 or v.development_remaining<4):
        return None
    score=v.scores[p]-sum(k=="point" for k,_ in v.development)
    top=max(s for i,s in enumerate(v.scores) if i!=p)
    if score<3 or top-score not in (0,1):
        return None
    next_hand=change(v.hand,COSTS["buy"])
    if any(x.kind in ("settlement","city") and covers(next_hand,COSTS[x.kind]) for x in v.actions):
        return None
    tile_exposure=0.
    builds=list(v.buildings)
    builds[a.args[0]]=(p,2 if a.kind=="city" else 1)
    for i,vertices in enumerate(TILES):
        if i==v.robber:continue
        pip=max(0,6-abs(7-v.board.numbers[i])) if v.board.numbers[i] else 0
        owned=[0]*4
        for t in vertices:
            b=builds[t]
            if b:owned[b[0]]+=b[1]
        if not owned[p]:continue
        # Movers are less likely to block their own best tile.
        for q in range(4):
            if q==p:continue
            available=.167+min(.38,.12*v.development_sizes[q])
            strength=max(0,owned[p]-.70*owned[q])
            tile_exposure=max(tile_exposure,pip*strength*available)
    rank_change=1.20 if score==top else .75
    contest=sum(i!=p and s>=score for i,s in enumerate(v.scores))
    return tile_exposure*rank_change*(.9+.12*contest)


def shuffled(seed,turn,rate):
    h=blake2s(f"{seed}/{turn}/public-point-control".encode(),digest_size=8).digest()
    return int.from_bytes(h,"big")/2**64<rate


class VisibleLeadBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,reveal):
        super().__init__(seed,seat,*args,offer=offer)
        self.reveal=reveal
        self.role_seed=seed
        self.role_turn=-1
        self.role_last=-100
        self.last_role=()
        self.role_checks=0
        self.role_changes=0
        self.markers=[]

    def choose(self,v):
        self.last_role=()
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if v.turn==self.role_turn or v.turn-self.role_last<16:return a
        x=pressure(v,a,lock or self.last_certificate or self.last_winning_quote)
        if x is None:return a
        self.role_turn=v.turn
        self.role_checks+=1
        self.markers.append(x)
        m,c,r=self.reveal
        if m=="hidden" or m=="state" and x>=c or m=="sham" and shuffled(self.role_seed,v.turn,r):
            self.role_last=v.turn
            self.role_changes+=1
            self.last_role=(a,BUY,x)
            return BUY
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return VisibleLeadBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),reveal=configure(cfg["visible_lead"]))
