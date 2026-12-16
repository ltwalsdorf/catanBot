"""Combine independent certified-safe action heads under an unchanged win search."""
from planning_purchase_choice import BUILD,configure as read_purchase,menu
from planning_robber_clock import RobberClockBot,configure as read_clock
from planning_winning_offer import (WinningOfferBot,policy as older,read_offer,read_commit,
    parameters,read_cards,read_counter,read_monopoly,read_premium,read_snake,read_defense)


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"clock","purchase"}:
        raise ValueError("Invalid action portfolio")
    if raw["clock"] is None and raw["purchase"] is None:
        raise ValueError("Empty action portfolio")
    return (None if raw["clock"] is None else read_clock(raw["clock"]),
            None if raw["purchase"] is None else read_purchase(raw["purchase"]))


class ActionPortfolioBot(RobberClockBot):
    def __init__(self,*args,offer,portfolio):
        clock,self.purchase=portfolio
        super().__init__(*args,offer=offer,clock=clock)
        self.last_purchase=()

    def choose(self,v):
        self.last_purchase=()
        self.last_robber_clock=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and
                       self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v) if self.robber_clock is not None else WinningOfferBot.choose(self,v)
        p=self.purchase
        if not p or protected or self.last_certificate or self.last_winning_quote or v.phase!="main":
            return a
        ranked=[]
        for b,x,prior,base in menu(self,v,a):
            if p["stage"]=="point-to-point" and not (a.kind in BUILD and b.kind in BUILD):continue
            ev=sum(w*z for w,z in zip(p["early_weights"],x))
            win=sum(w*z for w,z in zip(p["win_weights"],x))
            edge=(prior-base)*.033 if p["stage"]=="proxy" else p["mix"]*ev+(1-p["mix"])*win
            ranked.append((edge,prior,b))
        if not ranked:return a
        edge,_,b=max(ranked,key=lambda x:(x[0],x[1],x[2].kind,x[2].args))
        if edge<=p["floor"]:return a
        self.last_purchase=(a,b,edge)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-action-portfolio-v1":return older(seed,seat,cfg)
    return ActionPortfolioBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),portfolio=configure(cfg["action_portfolio"]))
