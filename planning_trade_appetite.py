"""Calibrate premiums using only past public deals and the proposed terms."""
from math import exp,isfinite
from simulator import Action,bank_rate
from planning_winning_offer import (WinningOfferBot, policy as older, parameters,read_snake,read_cards,
    read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-trade-appetite-v1"
FEATURES=("bias","payment_count","same_kind_payment","hand_size","buyer_score","seller_score",
          "buyer_bank_rate","turn","target_paid","target_neutral","others_paid","others_neutral",
          "target_counter_payment","others_counter_payment","target_paid_x_three","context_big_hand")
HISTORY=range(8,15)

class History:
    def __init__(self):
        self.total=[[0,0,0] for _ in range(4)]

    def update(self,events):
        for event in events:
            if event.kind not in ("trade","counter"):
                continue
            o=event.data[0]
            give,take=sum(o.give),sum(o.take)
            if event.kind=="trade":
                if give==take:
                    for p in (o.maker,o.target):self.total[p][1]+=1
                else:
                    self.total[o.maker if give>take else o.target][0]+=1
            elif give>take:
                # A public counter made at a loss is a positive willingness signal.
                # A rejection is never evidence about a private hand.
                self.total[o.maker][2]+=1

def features(v,h,buyer,seller,receipt,payment):
    out=next(i for i,n in enumerate(receipt) if n)
    paid,neutral,counter=h.total[buyer]
    peers=[h.total[p] for p in range(4) if p not in (buyer,seller)]
    big=float(sum(payment)==3)
    return (1.,big,(max(payment)-1)/2,min(14,v.hand_sizes[buyer])/10,v.scores[buyer]/9,
            v.scores[seller]/9,(bank_rate(v.board.ports,v.buildings,buyer,out)-2)/2,
            min(150,v.turn)/100,min(paid,3)/2,min(neutral,10)/5,
            min(sum(z[0] for z in peers),6)/4,min(sum(z[1] for z in peers),16)/10,
            min(counter,3)/2,min(sum(z[2] for z in peers),6)/4,big*min(paid,3)/2,
            max(0,v.hand_sizes[buyer]-7)/8)

def probability(beta,x):
    z=max(-30.,min(30.,sum(a*b for a,b in zip(beta,x))))
    return 1/(1+exp(-z))

def config(data):
    if not isinstance(data,dict) or set(data)!={"weights","context","blend","floor","anchor"}:
        raise ValueError("Invalid trade appetite settings")
    for k in ("weights","context"):
        v=data[k]
        if not isinstance(v,list) or len(v)!=len(FEATURES) or any(type(n) not in (int,float)
                    or not isfinite(n) or abs(n)>30 for n in v):
            raise ValueError("Invalid trade appetite coefficients")
    for k in ("blend","floor","anchor"):
        if type(data[k]) not in (int,float) or not isfinite(data[k]) or not 0<=data[k]<=1:
            raise ValueError("Invalid trade appetite profile")
    return tuple(data["weights"]),tuple(data["context"]),data["blend"],data["floor"],data["anchor"]

class AppetiteBot(WinningOfferBot):
    def __init__(self,*args,offer,appetite):
        super().__init__(*args,offer=offer)
        self.appetite=appetite
        self.history=History()
        self.shadow_off=False
        self.queries=0
        self.adjusted=0

    def observe(self,v):
        super().observe(v)
        self.history.update(v.events)

    def premium_options(self,v,rival,outgoing,hint,proactive=False):
        for value,take in super().premium_options(v,rival,outgoing,hint,proactive):
            w,c,blend,floor,anchor=self.appetite
            if self.shadow_off or not blend:
                yield value,take
                continue
            receipt=tuple(int(i==outgoing) for i in range(5))
            x=features(v,self.history,rival,v.seat,receipt,take)
            p=probability(w,x)
            reference=max(.03,anchor*.17+(1-anchor)*probability(c,x))
            # Use relative quote likelihood, not a replacement for affordability,
            # improvement, or the inherited leader and exact-win protections.
            multiplier=max(floor,min(1.75,p/reference))
            adjusted=value*(1+blend*(multiplier-1))
            self.queries+=1
            self.adjusted+=abs(adjusted-value)>1.e-10
            yield adjusted,take

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return AppetiteBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),appetite=config(cfg["trade_appetite"]))
