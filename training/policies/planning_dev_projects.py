"""Bounded same-turn searches for a real building unlocked by a development card."""
from functools import lru_cache
from math import isfinite
from planning_certified_finish import initial,score
from planning_extended_finish import Node,DEV,ORDER,actions,step
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-dev-projects-v1"
KEYS=("depth","width","quality","reserve","margin","hold_buy","card_scope")
FEATURES=("verified_point_now","paid_production_gain","point_cost_reserve","known_card_cost",
          "comparison_with_inherited_first_move","bounded_legal_full_turn")
BASE=(*ORDER,"end","buy")

def configure(c):
    if not isinstance(c,dict) or set(c)!=set(KEYS):raise ValueError("Invalid development project settings")
    n,w,q,r,m,b,s=(c[k] for k in KEYS)
    if (type(n) is not int or n not in (3,4,5) or type(w) is not int or not 1<=w<=6 or
        any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=5 for v in (q,r,m,b))
        or s not in ("all","cards","road")):raise ValueError("Invalid development project profile")
    return n,w,q,r,m,b,s

@lru_cache(maxsize=16384)
def value(board,robber,p,node,quality,reserve):
    s=node.board_state
    prod=production(board,s.buildings,robber)[p]
    goals=position_build_objectives(s.buildings,s.roads,p)
    near=max(((1+build_deficit(s.hand,COSTS[k]))**-1 for k,w in goals
              if k in ("city","settlement") and w>=4),default=0.)
    rates=tuple(bank_rate(board.ports,s.buildings,p,r) for r in range(5))
    liquid=sum(min(5,n)/max(2,r) for n,r in zip(s.hand,rates))
    return (3.4*score(s,p)+quality*(sum(prod)+.48*sum(min(x,.25) for x in prod))+
            reserve*(.31*liquid+.75*near)-.08*max(0,sum(s.hand)-7)+.22*len(node.dev))

def selected_cards(v,mode):
    return tuple(k for k in DEV if (mode=="all" or (k=="roads")== (mode=="road"))
                 and any(x.kind==k for x in v.actions))

def plan(v,anchor,settings):
    depth,width,quality,reserve,margin,buy_cost,scope=settings
    p=v.seat;board=v.board
    cards=selected_cards(v,scope)
    if not cards:return ()
    root=Node(initial(v),cards)
    base0=value(board,v.robber,p,root,quality,reserve)
    root_pts=score(root.board_state,p)
    def merit(node,steps):
        return value(board,v.robber,p,node,quality,reserve)-.075*len(steps)+(.14 if node.free else 0.)
    def marker(line):
        return (any(a.kind in DEV for a in line),any(a.kind in ("city","settlement") for a in line))
    def key(t):
        return (t[0], tuple((a.kind,a.args) for a in t[2]))
    def seed(a):
        nxt=step(root,p,board,a)
        return (merit(nxt,(a,)),nxt,(a,),(nxt,))
    starts=[seed(x) for x in v.actions if x.kind in ORDER and (x.kind not in DEV or x.kind in cards)]
    if not starts:return ()
    # Independent beams for the original first action and the alternatives.
    # Most turn states merge, so repeated bank cycles are not explored twice.
    # Keep the champion shadow allowed to discover its own practical projects.
    def sweep(firsts,search_alternative):
        layer=sorted(firsts,key=key,reverse=True)[:width]
        seen={root}
        best=None
        for d in range(1,depth+1):
            further={}
            for val,node,line,path in layer:
                used,built=marker(line)
                terminal=score(node.board_state,p)>=10
                payoff=(node.free==0 or terminal)
                if payoff and ((not search_alternative) or (used and built and len(line)>1)):
                    opt=(val,node,line,path)
                    if best is None or key(opt)>key(best):best=opt
                if terminal or d==depth:continue
                for x in actions(node,p,board,True,False):
                    if x.kind in DEV and x.kind not in cards:continue
                    new=step(node,p,board,x)
                    if new in seen:continue
                    line2=(*line,x)
                    rank=merit(new,line2)
                    option=(rank,new,line2,(*path,new))
                    old=further.get(new)
                    if old is None or key(option)>key(old):further[new]=option
            seen.update(t[1] for t in layer)
            layer=sorted(further.values(),key=key,reverse=True)[:width]
            if not layer:break
        return best
    original=sweep([x for x in starts if x[2][0]==anchor],False)
    shadow=original[0] if original else base0+(buy_cost if anchor.kind=="buy" else 0.)
    # If the legal incumbent action is a card outside scope, don't price it as
    # a pass. Those profiles are limited to their own comparison family.
    if original is None and anchor.kind not in ("buy","end"):return ()
    ranked=[x for x in starts if x[2][0]!=anchor]
    # Preserve a development-card entry even when ordinary deposits have a
    # higher immediate score; otherwise Road Building's delayed payoff is cut.
    project_starts=sorted(ranked,key=key,reverse=True)[:max(1,width-1)]
    card=max((x for x in ranked if x[2][0].kind in cards),key=key,default=None)
    if card and card not in project_starts:project_starts.append(card)
    candidate=sweep(project_starts,True)
    if not candidate:return ()
    val,node,line,path=candidate
    if score(node.board_state,p)<=root_pts or val-shadow<=margin:return ()
    return line,path,val-shadow

def matches(v,node):
    s=node.board_state
    return (v.buildings,v.roads,v.hand,v.bank)==(s.buildings,s.roads,s.hand,s.bank)

class DevProjectBot(WinningOfferBot):
    def __init__(self,*args,offer,projects):
        super().__init__(*args,offer=offer)
        self.projects=projects
        self.project_turn=-1
        self.tail=()
        self.shadow_off=False
        self.shadow_calls=0
        self.changed_values=0
        self.project_steps=0
        self.last_project=()

    def choose(self,v):
        self.last_project=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        last=self.last_offer
        a=super().choose(v)
        if self.shadow_off or protected or self.last_certificate or self.last_winning_quote or v.offer is not None:
            self.tail=()
            return a
        if self.tail:
            if self.project_turn==v.turn and active_seat(v)==v.seat:
                move,before,*_=self.tail[0]
                if move in v.actions and matches(v,before) and (
                        (v.phase=="free_road")==bool(before.free)):
                    self.tail=self.tail[1:]
                    self.last_offer=last
                    self.project_steps+=1
                    self.last_project=("continue",a,move)
                    return move
            self.tail=()
        if (self.project_turn==v.turn or v.phase!="main" or active_seat(v)!=v.seat or a.kind not in BASE
                or not 3<=v.scores[v.seat]<8 or max(v.scores)>=9 or sum(v.hand)<3
                or not selected_cards(v,self.projects[-1])):
            return a
        self.project_turn=v.turn
        self.shadow_calls+=1
        result=plan(v,a,self.projects)
        if not result:return a
        line,path,diff=result
        self.last_offer=last
        self.changed_values+=1
        self.last_project=("start",a,line,path,diff)
        self.tail=tuple(zip(line[1:],path[:-1]))
        return line[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return DevProjectBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),projects=configure(cfg["dev_projects"]))
