"""Recover from one rejected quote without touching a certified winning line."""
from dataclasses import dataclass, fields
from math import isfinite

from planning_winning_offer import WinningOfferBot, policy as older
from planning_winning_offer import (parameters,read_snake,read_cards,read_counter,
    read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_counteroffer import possible_builds, change_in_finish
from planning_trade_defense import active_seat
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,bundle,covers


@dataclass(frozen=True)
class Recovery:
    minimum: float
    memory: float
    risk: float
    bank_cost: float
    use_bank: int
    use_players: int


TUNE={"minimum":(0.01,2),"memory":(0.,2),"risk":(.1,8),"bank_cost":(.01,1),
      "use_bank":(0,1),"use_players":(0,1)}

def read_recovery(raw):
    if not isinstance(raw,dict) or set(raw)!={f.name for f in fields(Recovery)}:
        raise ValueError("Invalid recovery coefficients")
    for k,v in raw.items():
        lo,hi=TUNE[k]
        if type(v) not in (int,float) or not isfinite(v) or not lo<=v<=hi:
            raise ValueError("Invalid recovery setting "+k)
        if k.startswith("use_") and type(v) is not int:
            raise ValueError("Invalid recovery flag")
    return Recovery(**raw)


class RecoveryBot(WinningOfferBot):
    def __init__(self,*args,offer,recovery):
        super().__init__(*args,offer=offer)
        self.recovery=recovery
        self.recovery_pending=None
        self.failed_quote=None
        self.protected_quote=None
        self.last_recovery=()
        self.recovered_turn=-1
        # Bucket replies by price charged. Only observed replies to our own
        # offers contribute. Countering is willingness, not a confirmed deal.
        self.reply_book=[[[0.,0.] for _ in range(3)] for _ in range(4)]

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="turn":
                self.recovery_pending=self.failed_quote=self.protected_quote=None
                for row in self.reply_book:
                    for sample in row:sample[:]=[x*.96 for x in sample]
            elif e.kind=="offer":
                o=e.data[0]
                self.recovery_pending=o if o.maker==v.seat else None
                if o.maker==v.seat:self.failed_quote=None
            elif e.kind in ("reject","accept","counter"):
                previous=self.recovery_pending
                rival=e.data[0].maker if e.kind=="counter" else e.data[0]
                if previous is None or previous.target!=rival:continue
                index=max(0,min(2,sum(previous.take)-sum(previous.give)))
                n,y=self.reply_book[rival][index]
                self.reply_book[rival][index]=[n+1,y+{"reject":0.,"accept":1.,"counter":.24}[e.kind]]
                if e.kind=="reject" and (previous.target,previous.give,previous.take)!=self.protected_quote:
                    self.failed_quote=previous
                self.recovery_pending=self.protected_quote=None
            elif e.kind in ("trade","cancel"):
                self.recovery_pending=self.protected_quote=self.failed_quote=None

    def alternatives(self,v):
        old,p=self.failed_quote,self.recovery
        hand=v.hand
        own=v.seat
        points=v.scores[own]
        build=possible_builds(v,own)
        def immediate(after):
            return max(({"city":2.,"settlement":1.7}.get(kind,0.)
                         for kind in build if covers(after,COSTS[kind]) and not covers(hand,COSTS[kind])),default=0.)
        found=[]
        best_bank=0.
        for act in v.actions:
            if act.kind!="bank":continue
            out,take=act.args
            count=bank_rate(v.board.ports,v.buildings,own,out)
            g,t=bundle([out]*count),bundle([take])
            unlock=immediate(change(hand,g,t))
            gain=self.build_progress(v,change(hand,g,t))-self.build_progress(v,hand)
            if unlock:
                value=gain+unlock-p.bank_cost*(count-1)
                best_bank=max(best_bank,value)
                if p.use_bank and value>p.minimum:
                    found.append((value,act,"bank-build",1.,unlock))
        if not p.use_players:return found
        for out,n in enumerate(hand):
            if n<1:continue
            g=bundle([out])
            for incoming in range(5):
                if out==incoming:continue
                t=bundle([incoming])
                after=change(hand,g,t)
                unlock=immediate(after)
                if not unlock:continue
                for rival,visible_count in enumerate(v.hand_sizes):
                    if rival==own or not visible_count:continue
                    if (rival,g,t)==(old.target,old.give,old.take):continue
                    # Without credible belief mass we cannot value this alternative.
                    dist=self.beliefs(rival)
                    if not dist:continue
                    mass=advantage=threat=0.
                    obj=possible_builds(v,rival)
                    for rh,prob in sorted(dist.items(),key=lambda z:-z[1])[:24]:
                        if not covers(rh,t):continue
                        mass+=prob
                        changed=change(rh,t,g)
                        advantage+=prob*change_in_finish(rh,changed,obj)
                        if v.scores[rival]>=8 and change_in_finish(rh,changed,obj):
                            threat+=prob*(1.5 if v.scores[rival]>=9 else .7)
                    if mass<.16:continue
                    n,y=self.reply_book[rival][0]
                    # It must both be payable and be attractive to someone
                    # who has shown willingness at the balanced price.
                    posterior=(1.4+y)/(4.+n)
                    chance=min(.95,mass*(.34+p.memory*(posterior-.25))+.37*advantage)
                    gain=self.own_value(v,rival,g,t)+unlock
                    value=chance*gain-p.risk*threat
                    if value>max(p.minimum,best_bank) and not (v.scores[rival]>=9 and threat>=.04):
                        found.append((value,Action("offer",(rival,g,t)),"balanced-build",chance,unlock))
        return sorted(found,key=lambda row:(row[0],row[1].kind,row[1].args),reverse=True)

    def choose(self,v):
        self.last_recovery=()
        a=super().choose(v)
        if self.last_winning_quote:
            self.protected_quote=a.args
        if (a.kind!="end" or self.last_certificate or self.last_winning_quote or
            not self.failed_quote or self.recovered_turn==v.turn or self.last_offer!=v.turn or
            v.offer or active_seat(v)!=v.seat or Action("offer") not in v.actions):
            return a
        ranked=self.alternatives(v)
        if not ranked:return a
        self.last_recovery=ranked[0]
        self.recovered_turn=v.turn
        self.failed_quote=None
        return ranked[0][1]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-trade-recovery-v1":
        return older(seed,seat,cfg)
    return RecoveryBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),
        read_commit(cfg["commit_finish"]),offer=read_offer(cfg["winning_offer"]),
        recovery=read_recovery(cfg["trade_recovery"]))
