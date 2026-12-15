"""Use shared dice when valuing the short-run production race after robber placement."""
from functools import lru_cache
from math import isfinite
from board import TILES
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-robber-covariance-v1"
WEIGHTS=(.8,2.4,5.)
DICE=tuple(6-abs(7-n) for n in range(2,13))

def configure(c):
    if (type(c) is not dict or set(c)!={"mode","weight"} or c["mode"] not in ("joint","independent")
        or type(c["weight"]) not in (int,float) or not isfinite(c["weight"]) or not 0<=c["weight"]<=6):
        raise ValueError("Invalid robber covariance settings")
    return c["mode"],c["weight"]

@lru_cache(maxsize=2048)
def inputs(board,buildings,bank,blocker):
    # One roll, fixed board; exact single-recipient partial payment.
    rows=[[[0]*5 for _ in range(4)] for _ in DICE]
    for t,sites in enumerate(TILES):
        n=board.numbers[t];r=board.resources[t]
        if t==blocker or not n or n==7 or r is None:continue
        for j in sites:
            if (b:=buildings[j]):rows[n-2][b[0]][r]+=b[1]
    for row in rows:
        for r,stock in enumerate(bank):
            qty=[h[r] for h in row]
            if sum(qty)<=stock:continue
            sole=sum(q>0 for q in qty)==1
            for p in range(4):row[p][r]=min(qty[p],stock) if sole else 0
    return tuple(tuple(tuple(h) for h in row) for row in rows)

def expected(a):
    return sum(w*x for w,x in zip(DICE,a))/36.

def volatility(x,y,mode):
    ex,ey=expected(x),expected(y)
    vx=expected(tuple((z-ex)**2 for z in x))
    vy=expected(tuple((z-ey)**2 for z in y))
    if mode=="independent":return vx+vy
    return expected(tuple(((a-ex)-(b-ey))**2 for a,b in zip(x,y)))

def menu(bot,v,a,queued,mode):
    if queued or bot.last_certificate or bot.last_winning_quote or v.phase!="robber" or a.kind!="robber":
        return ()
    p=v.seat
    peers=[q for q in range(4) if q!=p]
    # Compare to the public front-runner; do not infer an unseen VP card.
    leader=max(peers,key=lambda q:(v.scores[q],-((q-p)%4)))
    lead=v.scores[p]-v.scores[leader]
    if not lead:return ()
    risk=min(1.,abs(lead)/2.) * (1. if lead<0 else -1.)
    own_weight=tuple(.7+.3/(1+n) for n in v.hand)
    def value(t):
        rows=inputs(v.board,v.buildings,v.bank,t)
        x=[sum(n*w for n,w in zip(row[p],own_weight)) for row in rows]
        y=[sum(row[leader]) for row in rows]
        return risk*volatility(x,y,mode)
    ref=bot.score(v,a)
    alternatives=[(b,bot.score(v,b)-ref) for b in v.actions if b.kind=="robber"
                  and b.args[0]!=a.args[0] and b.args[1]==a.args[1]]
    alternatives=[(b,g) for b,g in alternatives if g>=-2.4]
    if not alternatives:return ()
    start=value(a.args[0])
    return tuple((b,g,value(b.args[0])-start) for b,g in alternatives)

def select(a,rows,w):
    if not rows or not w:return a
    b,g,d=max(rows,key=lambda z:(z[1]+w*z[2],-z[0].args[0]))
    return b if d>0 and g+w*d>.04 else a

class CovarianceBot(WinningOfferBot):
    def __init__(self,*args,offer,covariance):
        super().__init__(*args,offer=offer)
        self.covariance=covariance
        self.covariance_info=None

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.covariance_info=None
        m,w=self.covariance
        if not w:return a
        rows=menu(self,v,a,queued,m)
        if not rows:return a
        b=select(a,rows,w)
        self.covariance_info=(a,b)
        return b

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return CovarianceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),covariance=configure(c["covariance"]))
