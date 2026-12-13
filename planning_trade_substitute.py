"""Only cancel a confirmed player trade when a proven bank/build line replaces it."""
from dataclasses import replace
from math import isfinite
from planning_certified_finish import initial,score,advance,steps
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat,payer_bundles
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_deficit

ARCH="planning-trade-substitute-v1"
FEATURES=("bias","net_paid","same_build","same_site","expected_point_edge","production_edge",
          "spend_edge","scarce_remaining_edge","own_over_seven_edge","rival_point_gain",
          "rival_dev_gain","rival_pressure","rival_next","rival_point_gain_times_pressure",
          "rival_gift_production_scarcity","best_bank_rate","shorter","own_score")
CONF=Action("confirm")
CANCEL=Action("cancel")
POINTS=("settlement","city")

def best(v,root):
    p=v.seat; before=score(root,p)
    rates=production(v.board,root.buildings,v.robber)[p]
    def score_line(path,node):
        now=score(node,p)
        # Compare deterministic point, production and actual hand price in that order.
        d=now-before
        dy=sum(production(v.board,node.buildings,v.robber)[p])-sum(rates)
        liquid=sum(min(2,h)/(1+3*y) for h,y in zip(node.hand,rates))
        return (d,dy+.055*liquid,-len(path),path,node,dy)
    choices=[]
    for a in steps(root,p,v.board,bank=True):
        if a.kind in POINTS:
            n=advance(root,p,v.board,a)
            choices.append(score_line((a,),n))
        elif a.kind=="bank":
            n=advance(root,p,v.board,a)
            for b in steps(n,p,v.board,bank=False):
                if b.kind in POINTS:
                    choices.append(score_line((a,b),advance(n,p,v.board,b)))
    return max(choices,key=lambda x:x[:3],default=None)

def menu(bot,v,original,protected=False):
    if (protected or bot.last_certificate or bot.last_winning_quote or original!=CONF or
        v.phase!="main" or v.offer is None or v.seat!=active_seat(v) or CANCEL not in v.actions):
        return ()
    p=v.seat;q,give,take=payer_bundles(v.offer,p)
    if sum(give)<sum(take) or v.scores[p]>=9:return ()
    root=initial(v)
    traded=replace(root,hand=change(v.hand,give,take))
    cancel=best(v,root)
    if cancel is None:return ()
    confirm=best(v,traded)
    if confirm is None:return ()
    cp,_,_,cline,cend,cy=cancel
    tp,_,_,tline,tend,ty=confirm
    if cp<tp or cy+1e-7<ty-.07:return ()
    # Teach only mechanically similar plans. Losing more than one additional
    # card is outside the scope of trading avoidance.
    card_edge=sum(cend.hand)-sum(tend.hand)
    if card_edge<-1:return ()
    rgoals=tuple(COSTS[k] for k in possible_builds(v,q))
    prior=bot.beliefs(q)
    feasible=[(h,w) for h,w in prior.items() if covers(h,take)]
    mass=sum(w for _,w in feasible)
    point=dev=0.
    for h,w in feasible:
        after=change(h,take,give)
        point+=w*(int(any(covers(after,z) for z in rgoals))-int(any(covers(h,z) for z in rgoals)))
        if v.development_remaining:
            dev+=w*(int(covers(after,COSTS["buy"]))-int(covers(h,COSTS["buy"])))
    point/=max(mass,1e-9);dev/=max(mass,1e-9)
    pressure=v.scores[q]/9
    rates=production(v.board,root.buildings,v.robber)
    rare=sum((a-b)/(1+4*y) for a,b,y in zip(cend.hand,tend.hand,rates[p]))
    scarce=sum((a-b)/(1+4*y) for a,b,y in zip(give,take,rates[q]))
    rate=bank_rate(v.board.ports,v.buildings,p,cline[0].args[0]) if cline[0].kind=="bank" else 1
    x=(1.,(sum(give)-sum(take))/3,float(cline[-1].kind==tline[-1].kind),
       float(cline[-1]==tline[-1]),float(cp-tp),(cy-ty)/.4,card_edge/3,rare/3,
       float(sum(cend.hand)>7)-float(sum(tend.hand)>7),point,dev,pressure,
       float((q-p)%4==1),point*pressure,scarce/3,rate/4,(len(tline)-len(cline))/2,v.scores[p]/9)
    return x,cline,tline

def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid trade substitute model")
    w,f=cfg["weights"],cfg["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or
        any(type(x) not in (int,float) or not isfinite(x) or abs(x)>16 for x in w) or
        type(f) not in (int,float) or not isfinite(f) or not 0<=f<=1):
        raise ValueError("Invalid trade substitute weights")
    return tuple(w),f

class TradeSubstituteBot(WinningOfferBot):
    def __init__(self,*args,offer,substitute):
        super().__init__(*args,offer=offer)
        self.substitute=substitute
        self.pending_trade=()
        self.pending_turn=-1
        self.last_substitute=()
        self.last_substitute_step=()
        self.shadow_off=False
        self.queries=0
        self.adjusted=0

    def choose(self,v):
        self.last_substitute=()
        self.last_substitute_step=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        before=self.last_offer
        a=super().choose(v)
        if self.pending_trade:
            line=self.pending_trade
            self.pending_trade=()
            if (not self.shadow_off and not protected and not self.last_certificate and not self.last_winning_quote and
                v.turn==self.pending_turn and v.phase=="main" and v.offer is None and v.seat==active_seat(v) and line[0] in v.actions):
                self.pending_trade=line[1:]
                self.last_substitute_step=line[0]
                self.last_offer=before
                return line[0]
        w,f=self.substitute
        if self.shadow_off or not any(w):return a
        data=menu(self,v,a,protected)
        if not data:return a
        x,path,trade=data
        self.queries+=1
        edge=sum(t*n for t,n in zip(w,x))
        if edge<=f:return a
        self.last_substitute=(a,path,trade,edge)
        self.pending_trade=path
        self.pending_turn=v.turn
        self.adjusted+=1
        return CANCEL

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return TradeSubstituteBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),substitute=configure(cfg["trade_substitute"]))
