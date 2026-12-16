"""Value a second setup settlement by a funded road-then-settlement sequence."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite
from board import EDGES,INCIDENT,NEIGHBORS,TOUCHES
from planning_snake import board_features,pair_value
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-opening-sequence-v1"
WEIGHTS=(1.5,4.,7.)
GOAL=(2,2,1,1) # Wood, brick, wool, grain; the road payment cannot be reused.

def configure(c):
    if (type(c) is not dict or set(c)!={"mode","weight"} or c["mode"] not in ("joint","independent")
        or type(c["weight"]) not in (int,float) or not isfinite(c["weight"]) or not 0<=c["weight"]<=8):
        raise ValueError("Invalid opening sequence settings")
    return c["mode"],c["weight"]

@lru_cache(maxsize=12288)
def roll_profile(board,first,second):
    rows=[[0]*4 for _ in range(13)]
    launch=[0]*4
    for s in (first,second):
        for t in TOUCHES[s]:
            r,n=board.resources[t],board.numbers[t]
            if r is None or r>=4 or not n or n==7:continue
            rows[n][r]+=1
            if s==second:launch[r]+=1
    out=defaultdict(int)
    for n in range(2,13):out[tuple(rows[n])]+=6-abs(7-n)
    return tuple(launch),tuple(sorted(out.items()))

@lru_cache(maxsize=49152)
def transitions(h,dist):
    return tuple((tuple(min(c,a+b) for c,a,b in zip(GOAL,h,d)),w/36.) for d,w in dist)

@lru_cache(maxsize=12288)
def milestone(launch,dist):
    """P(road at four AND total at eight) versus matched independent marginals."""
    rows={tuple(min(c,h) for c,h in zip(GOAL,launch)):1.}
    for _ in range(4):
        new=defaultdict(float)
        for h,p in rows.items():
            for hh,w in transitions(h,dist):new[hh]+=p*w
        rows=new
    p_early=sum(p for h,p in rows.items() if h[0] and h[1])
    state={(h,bool(h[0] and h[1])):p for h,p in rows.items()}
    for _ in range(4):
        nxt=defaultdict(float)
        for (h,early),p in state.items():
            for hh,w in transitions(h,dist):nxt[hh,early]+=p*w
        state=nxt
    joint=state.get((GOAL,True),0.)
    p_late=joint+state.get((GOAL,False),0.)
    return joint,p_early*p_late

def exits(v,first,second):
    # Approximate a one-paid-edge third site accessible from either legal free
    # road. Known rival pieces block the path; future placements are not known.
    b=v.buildings[:second]+((v.seat,1),)+v.buildings[second+1:]
    secured=set()
    first_roads=[e for e in INCIDENT[first] if v.roads[e]==v.seat]
    for site,edges in ((first,first_roads),(second,[e for e in INCIDENT[second] if v.roads[e] is None])):
        for e in edges:
            x,y=EDGES[e]; middle=y if x==site else x
            if b[middle] and b[middle][0]!=v.seat:continue
            for k in INCIDENT[middle]:
                if k==e or v.roads[k] is not None:continue
                i,j=EDGES[k];target=j if i==middle else i
                if b[target] is None and all(b[z] is None for z in NEIGHBORS[target]):
                    secured.add(target)
    return secured

def menu(bot,v,a,locked,mode):
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="setup_settlement"
        or a.kind!="settlement" or not bot.lookahead.forecast):return ()
    own=[i for i,b in enumerate(v.buildings) if b and b[0]==v.seat]
    if len(own)!=1:return ()
    f=own[0];profiles=board_features(v.board);weights=bot.lookahead
    def score(b):
        return bot.score(v,b)+weights.forecast*pair_value(profiles,f,b.args[0],weights)
    ref=score(a)
    short=sorted(((b,score(b)-ref) for b in v.actions if b!=a and b.kind=="settlement"),
                 key=lambda x:(-x[1],x[0].args))[:7]
    short=[(b,g) for b,g in short if g>=-3.]
    if not short:return ()
    def value(b):
        s=b.args[0]; access=exits(v,f,s)
        if not access:return 0.
        best=max(sum(profiles[i][0]) for i in access)
        x=milestone(*roll_profile(v.board,f,s))[mode=="independent"]
        return x*(.7+.3*min(1.2,best/10.))
    root=value(a)
    return tuple((b,g,value(b)-root) for b,g in short)

def select(a,rows,w):
    if not rows or not w:return a
    b,g,d=max(rows,key=lambda z:(z[1]+w*z[2],-z[0].args[0]))
    return b if d>0 and g+w*d>.025 else a

class OpeningSequenceBot(WinningOfferBot):
    def __init__(self,*args,offer,opening_sequence):
        super().__init__(*args,offer=offer)
        self.opening_sequence=opening_sequence
        self.sequence_info=None

    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        self.sequence_info=None
        m,w=self.opening_sequence
        if not w:return a
        rows=menu(self,v,a,locked,m)
        if not rows:return a
        b=select(a,rows,w)
        self.sequence_info=(a,b)
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return OpeningSequenceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),opening_sequence=configure(c["opening_sequence"]))
