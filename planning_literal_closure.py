"""A supervised recipient choice for fixed offers, fitted on confirmed transfers."""
from math import exp,isfinite

from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as previous,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_v2 import production
from simulator import Action,bank_rate,covers

ARCH="planning-literal-closure-v1"
FEATURES=("bias","payable","inherited_interest","point_risk","recipient_score","hand_size",
          "turn_distance","production_offer","production_payment","offer_port","payment_port",
          "bank_offer","bank_payment","late_turn","own_gain")


def settings(c):
    w,f=c["weights"],c["floor"]
    if (len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>20 for x in w)
        or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=1):
        raise ValueError("Invalid literal closure parameters")
    return tuple(w),f


def probability(w,x):
    return 1/(1+exp(-max(-30.,min(30.,sum(a*b for a,b in zip(w,x))))))


def features(bot,v,p,give,take):
    sell=give.index(1);buy=take.index(1)
    x,risk=bot.rival_terms(v,p,give,take)
    rate=production(v.board,v.buildings,v.robber)[p]
    avail=bot.tracker.afford_probability(p,take)
    return (1.,avail,x,risk,v.scores[p]/8,min(v.hand_sizes[p],12)/12,
            ((p-v.seat)%4)/3,min(1.,rate[sell]*3),min(1.,rate[buy]*3),
            (4-bank_rate(v.board.ports,v.buildings,p,sell))/2,
            (4-bank_rate(v.board.ports,v.buildings,p,buy))/2,
            v.bank[sell]/19,v.bank[buy]/19,min(v.turn,120)/120,
            max(-1.,min(1.,bot.own_value(v,p,give,take))))


def menu(bot,v,a,locked=False):
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or
        v.offer is not None or active_seat(v)!=v.seat or a.kind!="offer" or
        Action("offer") not in v.actions or max(v.scores)>=8):return ()
    q,give,take=a.args
    if q not in range(4) or sum(give)!=1 or sum(take)!=1 or not covers(v.hand,give):return ()
    start=features(bot,v,q,give,take)
    rows=[(q,start)]
    for p in range(4):
        if p in (q,v.seat) or not v.hand_sizes[p] or v.scores[p]>max(v.scores[q],6):continue
        x=features(bot,v,p,give,take)
        if x[1]>=max(.20,start[1]-.12) and x[3]<=start[3]+.02 and x[-1]>=start[-1]-.12:
            rows.append((p,x))
    return tuple(rows) if len(rows)>1 else ()


class LiteralClosureBot(WinningOfferBot):
    def __init__(self,*args,offer,literal_closure):
        super().__init__(*args,offer=offer)
        self.literal_closure=literal_closure
        self.closure_info=None

    def choose(self,v):
        self.closure_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        w,f=self.literal_closure
        rows=menu(self,v,a,locked) if f else ()
        if not rows:return a
        p,x=max(rows,key=lambda r:(probability(w,r[1]),r[0]==a.args[0],-r[0]))
        q=Action("offer",(p,*a.args[1:])) if probability(w,x)-probability(w,rows[0][1])>=f else a
        self.closure_info=(a,q)
        return q


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:return previous(seed,seat,model)
    return LiteralClosureBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        literal_closure=settings(model["literal_closure"]))
