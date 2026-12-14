"""Generate a domestic offer for port stock, then validate its maritime build."""
from dataclasses import replace
from math import isfinite

from planning_certified_finish import initial, steps
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,read_cards,
    read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit

ARCH="planning-port-bridge-v1"
OFFER=Action("offer")
END=Action("end")
CONFIRM=Action("confirm")


def configure(raw):
    keys=("max_rate","afford","demand","ideal","allow_premium")
    if not isinstance(raw,dict) or set(raw)!=set(keys):
        raise ValueError("Invalid port bridge fields")
    n,a,d,i,p=(raw[k] for k in keys)
    if (type(n) is not int or n not in (2,3,4) or
        any(type(x) not in (int,float) or not isfinite(x) for x in (a,d,i)) or
        not .05<=a<=.95 or not .01<=d<=.95 or not 0<=i<=.75 or type(p) is not bool):
        raise ValueError("Invalid port bridge range")
    return n,a,d,i,p


def build_sites(v):
    return tuple(a for a in steps(replace(initial(v),hand=(4,4,4,4,4)),v.seat,v.board,bank=False)
                 if a.kind in ("city","settlement"))


def bridge_terms(v,max_rate,premium):
    sites=build_sites(v)
    goals={a.kind:COSTS[a.kind] for a in sites}
    if not goals or any(covers(v.hand,k) for k in goals.values()):
        return ()
    rates=tuple(bank_rate(v.board.ports,v.buildings,v.seat,i) for i in range(5))
    # Preserve ordinary maritime point builds. The new offer must fill a
    # trunk deficit in that port stock, not just duplicate a directly legal plan.
    for a in v.actions:
        if a.kind!="bank":continue
        out,inc=a.args
        h=change(v.hand,bundle([out]*rates[out]),bundle([inc]))
        if any(covers(h,k) for k in goals.values()):return ()
    proposed=[]
    for kind,cost in goals.items():
        for sell,qty in enumerate(v.hand):
            if not qty:continue
            give=bundle([sell])
            paid=change(v.hand,give)
            if build_deficit(paid,cost)!=1:continue
            missing=next(i for i,k in enumerate(cost) if paid[i]<k)
            if not v.bank[missing]:continue
            for pivot,rate in enumerate(rates):
                missing_stock=rate-paid[pivot]
                if (pivot in (sell,missing) or cost[pivot] or rate>max_rate or
                    not 1<=missing_stock<=(2 if premium else 1)):
                    continue
                take=bundle([pivot]*missing_stock)
                landed=change(paid,take=take)
                converted=change(landed,bundle([pivot]*rate),bundle([missing]))
                if not covers(converted,cost) or covers(landed,cost):
                    continue
                proposed.append((give,take,Action("bank",(pivot,missing)),kind,rate,converted))
    return sites,tuple(proposed)


def quotes(bot,v,known_menu):
    max_rate,min_afford,min_demand,ideal,premium=bot.bridge
    menu=bridge_terms(v,max_rate,premium)
    if not menu:return ()
    sites,terms=menu
    if not terms:return ()
    p=v.seat
    exact={kind:max((a for a in sites if a.kind==kind),key=lambda a:bot.score(v,a))
           for kind in {row[3] for row in terms}}
    candidates=[]
    for q,n in enumerate(v.hand_sizes):
        if q==p or not n or v.scores[q]>=8:continue
        all_h=bot.beliefs(q)
        weight=sum(all_h.values())
        if not weight:continue
        peer=tuple(COSTS[k] for k in possible_builds(v,q))
        if v.development_remaining:
            peer=peer+(COSTS["buy"],)
        posterior=sorted(all_h.items(),key=lambda x:-x[1])[:24]
        for give,take,maritime,kind,rate,after in terms:
            offer=Action("offer",(q,give,take))
            if offer in known_menu or sum(take)>n:continue
            coverage=demand=risk=0.
            for h,w in posterior:
                if not covers(h,take):continue
                coverage+=w
                new=change(h,take,give)
                gain=max((build_deficit(h,c)-build_deficit(new,c) for c in peer),default=0)
                if gain>0:
                    demand+=w*(1. if any(covers(new,c) and not covers(h,c) for c in peer) else .60)
                if any(covers(new,c) and not covers(h,c) for c in peer if c!=COSTS["buy"]):
                    risk+=w
            coverage,demand,risk=(x/weight for x in (coverage,demand,risk))
            if coverage<min_afford or demand<min_demand:continue
            score=demand-.27*risk*max(0.,(v.scores[q]-3)/4)-.065*(rate-2)+.09*(sum(take)-1)
            score+=.06*(kind=="city")+.01*min(5,sum(after)-sum(COSTS[kind]))
            if score<ideal:continue
            candidates.append((score,offer,maritime,exact[kind],(coverage,demand,risk,rate)))
    return tuple(sorted(candidates,key=lambda x:-x[0]))


class PortBridgeBot(WinningOfferBot):
    def __init__(self,*args,offer,bridge):
        super().__init__(*args,offer=offer)
        self.bridge=bridge
        self.seen_quotes=set()
        self.last_bridge=()
        self.bridge_pending=None
        self.bridge_checks=0
        self.bridge_changes=0
        self.bridge_off=False

    def observe(self,v):
        super().observe(v)
        if not self.bridge_pending:return
        for e in v.events:
            if e.kind=="turn":
                self.bridge_pending=None
                break
            turn,request,bank,goal,stage=self.bridge_pending
            if stage==0 and e.kind=="trade":
                o=e.data[0]
                if o.maker==v.seat and (o.target,o.give,o.take)==request.args:
                    self.bridge_pending=(turn,request,bank,goal,1)
            elif stage==2 and e.kind=="bank_trade":
                s,paid,taken=e.data
                i,j=bank.args
                if s==v.seat and paid[i]>0 and taken==bundle([j]):
                    self.bridge_pending=(turn,request,bank,goal,3)

    def offers(self,v):
        for score,a in super().offers(v):
            self.seen_quotes.add(a)
            yield score,a

    def choose(self,v):
        self.seen_quotes=set()
        self.last_bridge=()
        before=self.last_offer
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.bridge_off or lock or self.last_certificate or self.last_winning_quote or v.phase!="main":
            return a
        if self.bridge_pending and v.offer is None and v.seat==active_seat(v):
            turn,request,bank,goal,stage=self.bridge_pending
            if turn==v.turn and stage==1 and bank in v.actions and a.kind not in ("city","settlement"):
                i,j=bank.args
                rate=bank_rate(v.board.ports,v.buildings,v.seat,i)
                if covers(change(v.hand,bundle([i]*rate),bundle([j])),COSTS[goal.kind]):
                    self.bridge_pending=(turn,request,bank,goal,2)
                    self.last_bridge=("bank",bank)
                    return bank
            elif turn==v.turn and stage==3 and goal in v.actions:
                self.bridge_pending=None
                self.last_bridge=("build",goal)
                return goal
        if (a!=END or before==v.turn or v.offer is not None or OFFER not in v.actions or
            v.turn<8 or v.scores[v.seat]>=8 or max(v.scores)>=9):
            return a
        self.bridge_checks+=1
        options=quotes(self,v,self.seen_quotes)
        if not options:return a
        _,request,bank,goal,x=options[0]
        self.bridge_pending=(v.turn,request,bank,goal,0)
        self.last_offer=v.turn
        self.bridge_changes+=1
        self.last_bridge=("offer",request,bank,goal,x)
        return request


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return PortBridgeBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),bridge=configure(cfg["port_bridge"]))
