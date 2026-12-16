"""Use a jointly normalized public hidden-point forecast to order robber actions."""
from functools import lru_cache
from math import comb,exp,isfinite

from board import TILES
from planning_deck_age import PurchaseLedger
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-joint-hidden-points-v1"


def snapshot(ledger,v):
    frame=ledger.snapshot(v)
    if frame is None and v.development_remaining!=0:
        return None
    # No deck left still permits inference about cards in opponents' hands.
    if (not ledger.valid or ledger.turn!=v.turn
            or tuple(map(len,ledger.slots))!=v.development_sizes):
        return None
    d=v.development_remaining
    k=5-sum(card=="point" for card,_ in v.development)
    ages=tuple(() if i==v.seat else tuple(sorted(min(5,(v.turn-t)//4) for t in xs))
               for i,xs in enumerate(ledger.slots))
    if not 0<=k<=d+sum(map(len,ages)):return None
    return d,k,ages


@lru_cache(maxsize=8192)
def polynomial(ages,k,b,s):
    coeff=[1.]+[0.]*k
    for age in ages:
        w=exp(b+s*age)
        for j in range(k,0,-1):
            coeff[j]+=w*coeff[j-1]
    return tuple(coeff)


@lru_cache(maxsize=8192)
def marginals(d,k,ages,b,s):
    """Odds per opponent, normalized over one fixed total shared with the deck."""
    q=[]
    for i,mine in enumerate(ages):
        other=tuple(sorted(a for j,ls in enumerate(ages) if j!=i for a in ls))
        x=polynomial(mine,k,b,s)
        y=polynomial(other,k,b,s)
        weights=[x[j]*sum(y[t]*comb(d,k-j-t) for t in range(k-j+1) if 0<=k-j-t<=d)
                 for j in range(k+1)]
        mass=sum(weights)
        q.append(tuple(w/mass for w in weights))
    return tuple(q)


def configure(c):
    if not isinstance(c,dict) or set(c)!={"intercept","slope","gain"}:
        raise ValueError("Invalid joint hidden point fields")
    x=tuple(c[k] for k in ("intercept","slope","gain"))
    if any(type(v) not in (int,float) or not isfinite(v) for v in x) or not -2<=x[0]<=2 or not 0<=x[1]<=1 or not 0<=x[2]<=8:
        raise ValueError("Invalid joint hidden point values")
    return x


def menu(bot,v,a,locked):
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="robber"
            or a.kind!="robber" or v.scores[v.seat]>=9):
        return ()
    frame=snapshot(bot.ledger,v)
    if frame is None:return ()
    b,s,g=bot.hidden_model
    probs=marginals(*frame,b,s)
    risk=[]
    for i,z in enumerate(probs):
        n=v.scores[i]
        risk.append(0. if i==v.seat or n>=9 else sum(z[max(0,9-n):])+.25*sum(z[max(1,8-n):]))
    if max(risk)<=.06:return ()
    def bonus(a):
        tile,victim=a.args
        n=v.board.numbers[tile]
        pips=(6-abs(7-n))/5 if n else 0.
        blocked=sum(z[1]*risk[z[0]] for j in TILES[tile] if (z:=v.buildings[j]))
        return pips*blocked+(.35*risk[victim] if victim is not None else 0.)
    initial=bot.score(v,a)
    if initial>=100:return ()
    ref=bonus(a)
    return tuple((q,value-initial,bonus(q)-ref) for q in v.actions if q.kind=="robber" and q!=a
                 if initial-3<= (value:=bot.score(v,q))<100)


class JointHiddenBot(WinningOfferBot):
    def __init__(self,*args,offer,hidden):
        super().__init__(*args,offer=offer)
        self.hidden_model=hidden
        self.ledger=PurchaseLedger()
        self.hidden_info=None

    def observe(self,v):
        super().observe(v)
        self.ledger.observe(v.events)

    def choose(self,v):
        self.hidden_info=None
        locked=bool(self.cert_queue)
        a=super().choose(v)
        gain=self.hidden_model[2]
        if not gain:return a
        rows=menu(self,v,a,locked)
        top=max(rows,key=lambda x:(x[1]+gain*x[2],repr(x[0].args)),default=None)
        if top is None:return a
        q,g,d=top
        if g+gain*d<=.045:q=a
        self.hidden_info=(a,q)
        return q


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return JointHiddenBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),hidden=configure(c["joint_hidden_points"]))
