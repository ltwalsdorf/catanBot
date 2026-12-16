"""Infer public play style to calibrate ordinary trade quotes without bot IDs."""
from collections import Counter
from math import exp,isfinite
from planning_trade_memory import QuoteBook,features,prob,COARSE
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-style-trade-v1"
TYPES=("incumbent","graph","frozen")
TOKENS=("roll","offer","counter","accept","reject","bank_trade","city","settlement","road","buy","development")
EXTRA=6
WIDTH=COARSE+EXTRA

class PublicStyle:
    def __init__(self):
        self.rows=tuple(Counter() for _ in range(4))

    def observe(self,events):
        for e in events:
            if e.viewers is not None:continue
            k=e.kind
            if k in ("offer","counter"):
                p=e.data[0].maker
            elif k=="build":
                p,k=e.data[:2]
                if k not in ("city","settlement","road"):continue
            elif k in TOKENS:
                p=e.data[0]
            else:continue
            self.rows[p][k]+=1

    def vector(self,p):
        return tuple(self.rows[p][k] for k in TOKENS)


def distribution(counts,logs):
    # This is a smoothed style score, not a claim to identify the actual bot.
    n=sum(counts)
    if n<6:return (1/3,)*3
    strength=min(.29,3./n)
    z=[strength*sum(a*b for a,b in zip(counts,row)) for row in logs]
    e=[exp(v-max(z)) for v in z]
    s=sum(e)
    return tuple(v/s for v in e)


def vector(x,counts,logs):
    a,b,_=distribution(counts,logs)
    i,j=a-1/3,b-1/3
    return (*x[:COARSE],i,j,i*x[1],j*x[1],i*x[4],j*x[4])

def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"style","weights","generic","scale"}:
        raise ValueError("Invalid trade style configuration")
    m,w,g,s=(raw[x] for x in ("style","weights","generic","scale"))
    if not isinstance(m,list) or len(m)!=len(TYPES):raise ValueError("Invalid style matrix")
    def check(z,n):
        return isinstance(z,list) and len(z)==n and all(type(x) in (float,int) and isfinite(x) and abs(x)<=25 for x in z)
    if (not all(check(x,len(TOKENS)) for x in m) or not check(w,WIDTH) or not check(g,WIDTH)
        or type(s) not in (int,float) or not isfinite(s) or not 0<=s<=4):
        raise ValueError("Out-of-range trade style coefficients")
    return tuple(map(tuple,m)),tuple(w),tuple(g),s


class StyleTradeBot(WinningOfferBot):
    def __init__(self,*a,offer,style,**kw):
        super().__init__(*a,offer=offer,**kw)
        self.style=style
        self.style_book=PublicStyle()
        self.quote_book=QuoteBook()
        self.style_info=None
        self._style_menu=None
    def observe(self,v):
        super().observe(v)
        self.style_book.observe(v.events)
        self.quote_book.observe(e for e in v.events if e.viewers is None)
    def choose(self,v):
        self.style_info=None;self._style_menu=None
        a=super().choose(v)
        if self._style_menu and not self.last_winning_quote and not self.last_certificate:
            anchor,signal=self._style_menu
            self.style_info=(anchor,a,signal)
        return a
    def offers(self,v):
        base=list(super().offers(v))
        m,w,g,scale=self.style
        if not base or not scale or v.scores[v.seat]>=8:
            yield from base;return
        out=[]
        for prior,a in base:
            target,give,take=a.args
            if target is None or prior<=0 or sum(self.style_book.vector(target))<6:
                out.append((prior,a,0.));continue
            x=features(self.quote_book,v,target,give,take,self.beliefs(target))
            enc=vector(x,self.style_book.vector(target),m)
            d=prob(w,enc)-prob(g,enc)
            out.append((prior*(1+max(-.32,min(.32,scale*d))),a,d))
        if any(abs(z)>1e-9 for _,_,z in out):
            self._style_menu=(max(base,key=lambda t:t[0])[1],max(abs(z) for _,_,z in out))
        yield from ((s,a) for s,a,d in out)

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return StyleTradeBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),style=read(c["style_trade"]))
