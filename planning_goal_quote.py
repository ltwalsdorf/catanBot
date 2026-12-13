"""Reprice no trade: swap a requested card only to fund one fixed action."""
from math import isfinite
from dataclasses import replace
from planning_certified_finish import initial,steps
from planning_joint_quote import risk_rows
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit

ARCH="planning-goal-quote-v1"
ARMS=("reference","conversion","maritime")
FEATURES=("bias","new_affordable","affordable_delta","new_appetite","appetite_delta","rival_point_delta",
          "own_retained_reserve","city","settlement","development","bank_available","bank_cost",
          "own_points","rival_points","incoming_count")


def objective(bot,v):
    """Pick before considering quote alternatives; retain the exact site."""
    sites=[a for a in steps(replace(initial(v),hand=(4,4,4,4,4)),v.seat,v.board,bank=False)
           if a.kind in ("city","settlement")]
    # The deterministic finish enumerator excludes random development purchases.
    if v.development_remaining:
        sites.append(Action("buy"))
    if not sites or any(covers(v.hand,COSTS[a.kind]) for a in sites):
        return None
    return max(sites,key=lambda a:((1.0 if a.kind!="buy" else .52)
              /(1+build_deficit(v.hand,COSTS[a.kind])),bot.score(v,a)))


def menu(bot,v,a,before,queued):
    if (queued or bot.last_certificate or bot.last_winning_quote or before==v.turn or
            v.phase!="main" or v.offer is not None or v.seat!=active_seat(v) or
            v.scores[v.seat]>=8 or a.kind!="offer" or Action("offer") not in v.actions):
        return ()
    p,give,take=a.args
    if p not in range(4) or p==v.seat or v.scores[p]>=8 or not 1<=sum(give)<=2 or sum(take)!=sum(give):
        return ()
    if not covers(v.hand,give):
        return ()
    g=objective(bot,v)
    if g is None:
        return ()
    cost=COSTS[g.kind]
    if covers(change(v.hand,give,take),cost):
        return ()
    options=[]
    for i,n in enumerate(take):
        if not n:continue
        for j in range(5):
            if i==j or give[j]:continue
            h=tuple(q-(k==i)+(k==j) for k,q in enumerate(take))
            after=change(v.hand,give,h)
            if covers(after,cost):
                options.append((h,after))
    if not options:
        return ()
    risk=risk_rows(bot,v,p,give,[take,*[h for h,_ in options]],cost)
    if not risk:
        return ()
    x=risk[take]
    alternatives=[]
    for h,after in options:
        y=risk[h]
        if y[0]<max(.075,.58*x[0]) or y[2]>max(.08,x[2]+.09):
            continue
        if bot.own_value(v,p,give,h)<=0:
            continue
        reserve=sum(min(2,c-d) for c,d in zip(after,cost))/8
        rank=.33*y[0]+.70*y[1]-.29*y[2]+.035*reserve
        alternatives.append((rank,h,y,reserve))
    if not alternatives:
        return ()
    _,h,y,reserve=max(alternatives)
    bank=[]
    for b in v.actions:
        if b.kind!="bank":continue
        out,inc=b.args
        cost_n=bank_rate(v.board.ports,v.buildings,v.seat,out)
        new=change(v.hand,bundle([out]*cost_n),bundle([inc]))
        if covers(new,cost):
            bank.append((cost_n, -sum(min(2,c-d) for c,d in zip(new,cost)), b))
    n,_,fallback=min(bank,key=lambda row:row[:2],default=(0,0,None))
    feats=(1.,y[0],y[0]-x[0],y[1],y[1]-x[1],y[2]-x[2],reserve,
           float(g.kind=="city"),float(g.kind=="settlement"),float(g.kind=="buy"),
           float(fallback is not None),n/4,v.scores[v.seat]/8,v.scores[p]/8,sum(take)/2)
    return g,Action("offer",(p,give,h)),fallback,feats


def configure(c):
    if not isinstance(c,dict) or set(c)!={"weights","floor"}:
        raise ValueError("Invalid goal quote checkpoint")
    w,f=c["weights"],c["floor"]
    if (type(w) is not list or len(w)!=len(FEATURES)
            or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w)
            or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid goal quote values")
    return tuple(w),f


class GoalQuoteBot(WinningOfferBot):
    def __init__(self,*args,offer,goal_quote):
        super().__init__(*args,offer=offer)
        self.goal_weights,self.goal_floor=goal_quote
        self.last_goal_quote=()

    def choose(self,v):
        self.last_goal_quote=()
        prev=self.last_offer
        queued=bool(self.cert_queue)
        a=super().choose(v)
        if any(self.goal_weights):
            data=menu(self,v,a,prev,queued)
            if data:
                goal,b,bank,x=data
                if sum(w*z for w,z in zip(self.goal_weights,x))>self.goal_floor:
                    self.last_goal_quote=(a,b,goal)
                    return b
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return GoalQuoteBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),goal_quote=configure(cfg["goal_quote"]))
