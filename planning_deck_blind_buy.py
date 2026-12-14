"""Score ordinary buy-vs-hold decisions using a public paired-outcome head."""
from math import isfinite
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS
from weighted_bot import build_deficit

ARCH="planning-deck-blind-buy-v1"
BUY=Action("buy")
CONTEXTS=("bias","legacy_margin","own_vp","lead_margin","turn","hand_total","overflow_now",
          "overflow_after_buy","ore_rate","wheat_rate","sheep_rate","wheat_ore_reserve",
          "can_city","can_settlement","dev_remaining","own_knights","held_knights","army_gap",
          "alt_end","alt_bank","alt_road","alt_point","free_bank_route","road_committed")

def choose_pair(bot,v,a,queued=False):
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or
        v.offer is not None or BUY not in v.actions or v.scores[v.seat]>=8 or max(v.scores)>=9 or
        v.turn<8 or a.kind not in ("buy","road","city","settlement","bank","end")):
        return None
    if a==BUY:
        rows=[(bot.score(v,b),b) for b in v.actions if b.kind in ("road","city","settlement","bank","end")]
        if not rows:return None
        alt_value,other=max(rows,key=lambda x:x[0])
    else:
        other=a
        alt_value=bot.score(v,a)
    buy_value=bot.score(v,BUY)
    if max(buy_value,alt_value)>=100 or abs(buy_value-alt_value)>4.5:return None
    p=v.seat;n=sum(v.hand)
    income=production(v.board,v.buildings,v.robber)[p]
    leader=max(v.scores[i] for i in range(4) if i!=p)
    own=v.scores[p]
    own_knights=v.knights_played[p]
    held_knights=sum(k=="knight" for k,t in v.development)
    army_gap=max(3,1+max(v.knights_played[i] for i in range(4) if i!=p))-own_knights-held_knights
    x=(1.,(buy_value-alt_value)/4.5,own/8,(own-leader)/8,min(v.turn,110)/110,min(n,15)/15,
       float(n>7),float(n>10),income[4],income[3],income[2],
       1/(1+build_deficit(v.hand,COSTS["city"])),float(any(b.kind=="city" for b in v.actions)),
       float(any(b.kind=="settlement" for b in v.actions)),v.development_remaining/25,
       min(4,own_knights)/4,min(3,held_knights)/3,max(-1.,min(1.,army_gap/4)),
       float(other.kind=="end"),float(other.kind=="bank"),float(other.kind=="road"),
       float(other.kind in ("city","settlement")),float(any(b.kind=="bank" for b in v.actions)),
       v.roads.count(p)/15)
    return other,x

def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor"}:
        raise ValueError("Invalid deck-blind purchase checkpoint")
    w,f=raw["weights"],raw["floor"]
    if (not isinstance(w,list) or len(w)!=len(CONTEXTS) or any(
        type(x) not in (int,float) or not isfinite(x) or abs(x)>8 for x in w
    ) or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid deck-blind purchase coefficients")
    return tuple(w),f

def selection(w,x,floor):
    # Positive prefers buy; negative prefers its actual legal competitor.
    y=sum(k*s for k,s in zip(w,x))+.025*x[1]
    return (1 if y>floor else -1 if y<-floor else 0),y

class DeckBlindBot(WinningOfferBot):
    def __init__(self,*args,offer,blind):
        super().__init__(*args,offer=offer)
        self.blind=blind
        self.deck_info=None
        self.last_edit_turn=None
    def choose(self,v):
        self.deck_info=None
        queued=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.last_edit_turn==v.turn:return a
        pair=choose_pair(self,v,a,queued)
        if pair is None:return a
        other,x=pair
        w,f=self.blind
        sign,y=selection(w,x,f)
        b=BUY if sign>0 else other if sign<0 else a
        self.deck_info=(a,b,y)
        if b!=a:self.last_edit_turn=v.turn
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return DeckBlindBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),blind=read(c["deck_blind_buy"]))
