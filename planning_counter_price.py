"""Choose between two and three cards for the same one-card counteroffer."""
from math import isfinite
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_deficit

ARCH="planning-counter-price-v1"
FEATURES=("bias","three_cards","own_value","own_funded_point","own_development_gain",
          "own_near_city","rival_funded_point","rival_score","own_score","rival_inventory",
          "rival_liquid_cards","proved_bundle_coverage","can_use_bank","need_of_given_card",
          "dominant_requested_resource","original_offer_overlap","requested_concentration",
          "rival_late","my_discard_risk","early")

def menu(bot,v,a,protected=False):
    o=v.offer
    if (protected or bot.last_certificate or bot.last_winning_quote or not o or v.phase!="main" or
        a.kind!="counter" or o.target!=v.seat or o.maker!=active_seat(v) or
        Action("counter") not in v.actions or v.scores[o.maker]>=9 or v.scores[v.seat]>=9):
        return (),()
    rival,give,take=a.args;p=v.seat
    size=sum(take)
    if rival!=o.maker or sum(give)!=1 or size not in (2,3) or not covers(v.hand,give):
        return (),()
    goods=give.index(1)
    if not o.take[goods]:return (),()
    weights=bot.beliefs(rival)
    if not weights:return (),()
    hinted=[(h,w) for h,w in weights.items() if covers(h,o.give)]
    posterior=hinted if hinted else tuple(weights.items())
    total=sum(w for _,w in posterior)
    if total<=0:return (),()
    econ=production(v.board,v.buildings,v.robber)
    goals=[COSTS[k] for k in possible_builds(v,p)]
    enemy=[COSTS[k] for k in possible_builds(v,rival)]
    def features(bundle):
        net=sum(bundle)
        after=change(v.hand,give,bundle)
        eligible=[(h,w) for h,w in posterior if covers(h,bundle)]
        afford=sum(w for _,w in eligible)
        achieved=max((float(covers(after,c) and not covers(v.hand,c)) for c in goals),default=0.)
        buy=(1/(1+build_deficit(after,COSTS["buy"]))-1/(1+build_deficit(v.hand,COSTS["buy"]))) if v.development_remaining else 0.
        enemy_ready=liq=need=0.
        for h,w in eligible:
            new=change(h,bundle,give)
            enemy_ready+=w*any(covers(new,c) and not covers(h,c) for c in enemy)
            liq+=w*sum(max(0,x-1) for x in new)
            need+=w*max((build_deficit(h,c)-build_deficit(change(h,take=give),c)
                         for c in (*enemy,COSTS["buy"])),default=0)
        return (1.,float(net==3),bot.own_value(v,rival,give,bundle)/5,achieved,buy,
                1/(1+build_deficit(after,COSTS["city"])),enemy_ready/max(afford,1e-10),v.scores[rival]/9,
                v.scores[p]/9,v.hand_sizes[rival]/10,liq/(7*max(afford,1e-10)),afford/total,
                float(bank_rate(v.board.ports,v.buildings,rival,goods)<=net),
                need/max(afford,1e-10)*(1-min(.75,econ[rival][goods])),max(bundle)/3,
                sum(min(x,y) for x,y in zip(bundle,o.give))/3,
                sum(n*n for n in bundle)/9,float(v.scores[rival]>=7),max(0,sum(after)-7)/6,
                max(0.,1-v.turn/90))
    base=features(take)
    pairs=[]
    for k,n in enumerate(take):
        # Same exported card and a nested requested bundle. No one-for-one
        # discounts and no replacing the resource the seller negotiated for.
        if k==goods or not n:continue
        amount=n+(1 if size==2 else -1)
        other=take[:k]+(amount,)+take[k+1:]
        if sum(other)>v.hand_sizes[rival]:continue
        x=features(other)
        if x[2]<=0 or x[2]<base[2]-.14 or x[6]>base[6]+.035 or x[11]<.06:continue
        if not bot.assess(v,rival,give,other)[1]:continue
        pairs.append((Action("counter",(rival,give,other)),x))
    return (base,tuple(pairs)) if pairs else ((),())

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"close","outcome","floor","weight"}:
        raise ValueError("Invalid premium price model")
    def coeff(k):
        w=raw[k]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(
                type(a) not in (int,float) or not isfinite(a) or abs(a)>16 for a in w):
            raise ValueError("Invalid premium coefficients")
        return tuple(w)
    f,w=raw["floor"],raw["weight"]
    if any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=1 for x in (f,w)):
        raise ValueError("Invalid premium margins")
    return coeff("close"),coeff("outcome"),f,w

def blended(cfg,a,b):
    from math import exp
    close,effect,_,weight=cfg
    def score(x):
        p=1/(1+exp(-max(-25,min(25,sum(w*t for w,t in zip(close,x))))))
        # Use expected net cards rather than just the advertised price.
        return weight*p*(.07+.075*x[1]+.15*max(-.4,x[2]))+sum(w*t for w,t in zip(effect,x))
    return score(b)-score(a)

class CounterPriceBot(WinningOfferBot):
    def __init__(self,*args,offer,price):
        super().__init__(*args,offer=offer)
        self.price=price
        self.shadow_off=False
        self.last_price=()
        self.queries=0
        self.adjusted=0

    def choose(self,v):
        self.last_price=()
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.shadow_off or not any(self.price[1]):return a
        base,options=menu(self,v,a,lock)
        if not options:return a
        self.queries+=1
        gain,b=max(((blended(self.price,base,x),b) for b,x in options),key=lambda x:x[0])
        if gain<=self.price[2]:return a
        self.last_price=(a,b,gain)
        self.adjusted+=1
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return CounterPriceBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),price=configure(cfg["counter_price"]))
