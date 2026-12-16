"""Prefer opening pairs that retain usable production when one hex is blocked."""
from functools import lru_cache
from math import isfinite

from board import TILES, TOUCHES
from planning_snake import BLOCK, board_features, legal_mask, pair_value, project
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import SETUP

ARCH="planning-robber-resilient-draft-v1"


def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"stress","tail","scope"}:
        raise ValueError("Invalid robber-resilient draft parameters")
    w,t,s=(cfg[k] for k in ("stress","tail","scope"))
    if (any(type(x) not in (int,float) or not isfinite(x) for x in (w,t)) or
        not 0<=w<=3 or not 0<=t<=1 or s not in ("both","second")):
        raise ValueError("Invalid stress, tail, or draft scope")
    return w,t,s


def utility(rate):
    wood,brick,wool,wheat,ore=rate
    # Raw throughput, independent resource presence, and complementary rolls
    # for expansion and the grain/ore development engine.
    return (.08*sum(rate)+.19*sum(x>0 for x in rate)+.12*min(wood,brick)
            +.11*min(wool,wheat,ore)+.12*min(wheat/2,ore/3))


@lru_cache(maxsize=8192)
def shocks(board,first,second):
    """Loss if exactly one active hex is blocked, including shared-hex double hits."""
    counts={}
    for site in (first,second):
        for tile in TOUCHES[site]:
            if board.resources[tile] is not None and board.numbers[tile]:
                counts[tile]=counts.get(tile,0)+1
    rates=[0]*5
    for tile,copies in counts.items():
        rates[board.resources[tile]]+=copies*(6-abs(7-board.numbers[tile]))
    undefended=utility(rates)
    out=[]
    for tile,copies in sorted(counts.items()):
        pips=6-abs(7-board.numbers[tile])
        remaining=rates.copy()
        remaining[board.resources[tile]]-=copies*pips
        out.append((tile,copies*pips,undefended-utility(remaining)))
    return tuple(out)


def block_risk(board,first,second,enemy_strength,tail):
    rows=shocks(board,first,second)
    if not rows:
        return 0.
    # Shared land is somewhat safer than solitary high-pip production because
    # some rival owners avoid placing on themselves. No simulated private
    # information or assumption about where the actual robber will land.
    weights=[pip/(1.+.22*enemy_strength[tile]) for tile,pip,_ in rows]
    mean=sum(w*z[2] for w,z in zip(weights,rows))/sum(weights)
    return (1.-tail)*mean+tail*max(loss for _,_,loss in rows)


def opening_menu(bot,v,anchor,stress,tail,scope):
    if v.phase!="setup_settlement" or anchor.kind!="settlement" or not bot.lookahead.forecast:
        return ()
    occupied=[next((i for i,b in enumerate(v.buildings) if b and b[0]==s),None) for s in range(4)]
    n=sum(b is not None for b in v.buildings)
    me=v.seat
    if n>=len(SETUP) or SETUP[n]!=me:
        return ()
    first=occupied[me]
    if first is None and scope=="second":
        return ()
    p=bot.lookahead
    legal=[a for a in v.actions if a.kind=="settlement"]
    base={a:bot.score(v,a) for a in legal}
    if anchor not in base:
        return ()
    mask=legal_mask(v.buildings)
    profiles=board_features(v.board)
    enemy=tuple(sum(b[1] for i in corners if (b:=v.buildings[i]) and b[0]!=me)
                for corners in TILES)
    peers=SETUP[n+1:]
    before=peers[:peers.index(me)] if first is None else ()
    choices=sorted(legal,key=base.get,reverse=True)[:14] if first is None else legal
    if anchor not in choices:
        choices.append(anchor)
    def rank(a):
        site=a.args[0]
        if first is not None:
            base_pair=pair_value(profiles,first,site,p)
            risk=block_risk(v.board,first,site,enemy,tail)
            return base[a]+p.forecast*base_pair,base[a]+p.forecast*base_pair-stress*risk,risk
        visits=[]
        possible0=mask&~BLOCK[site]
        assumed=occupied[:]
        assumed[me]=site
        for style in ((0,1,2) if before else (0,)):
            possible,_=project(profiles,possible0,assumed,before,style)
            top=sorted(((pair_value(profiles,site,t,p),t) for t in range(len(BLOCK))
                         if possible&(1<<t)),reverse=True)[:5]
            if not top:
                return None
            values=tuple((p.forecast*prior-stress*block_risk(v.board,site,t,enemy,tail),prior,t)
                         for prior,t in top)
            adjusted,_,second=max(values)
            visits.append((p.forecast*top[0][0],adjusted,block_risk(v.board,site,second,enemy,tail)))
        def average(j):
            a=[t[j] for t in visits]
            return (sum(a)/len(a)+p.floor*min(a))/(1.+p.floor)
        return base[a]+average(0),base[a]+average(1),sum(t[2] for t in visits)/len(visits)
    ref=rank(anchor)
    if ref is None:
        return ()
    rows=[]
    for a in choices:
        if a==anchor:
            continue
        row=rank(a)
        if row is not None and ref[0]-row[0]<=1.5 and row[1]>ref[1]+.012 and row[2]<ref[2]-1e-8:
            rows.append((a,row[1]-ref[1],ref[2]-row[2],row[0]-ref[0]))
    return tuple(rows)


class RobberResilientDraft(WinningOfferBot):
    def __init__(self,*args,offer,draft_stress):
        super().__init__(*args,offer=offer)
        self.draft_stress=draft_stress
        self.last_stress=()
        self.stress_queries=0
        self.stress_changed=0
        self.shadow_off=False

    def choose(self,v):
        self.last_stress=()
        a=super().choose(v)
        w,t,s=self.draft_stress
        if self.shadow_off or not w or v.phase!="setup_settlement" or self.last_certificate:
            return a
        self.stress_queries+=1
        choice=max(opening_menu(self,v,a,w,t,s),key=lambda row:row[1],default=None)
        if not choice:
            return a
        self.stress_changed+=1
        self.last_stress=(a,*choice)
        return choice[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return RobberResilientDraft(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),draft_stress=configure(cfg["draft_stress"]))
