"""Transfer action value only from nearby, independently simulated public positions."""
from math import isfinite

from planning_nonlinear_choice import menu as choice_menu
from planning_successor_value import FEATURES,KINDS,eligible
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-local-choice-v1"
COORDS=11
LINEAR=1+COORDS+2*len(KINDS)


def encode(anchor,alt,x):
    start=6+len(FEATURES)
    # Compact normalized coordinates, preserving distinct action families.
    fields=(x[1],x[2],x[3],x[4],x[5],x[6+4],x[start+1],x[start+2],
            x[start+5],x[start+10],x[start+12])
    return (KINDS.index(anchor),KINDS.index(alt),*(max(-8,min(8,round(f*8))) for f in fields))


def linear_input(z):
    a,b,*v=z
    return (1.,*(x/8 for x in v),*(float(a==i) for i in range(len(KINDS))),
            *(float(b==i) for i in range(len(KINDS))))


def distance(z,q):
    return (12*(z[0]!=q[0])+16*(z[1]!=q[1])+sum((a-b)**2 for a,b in zip(z[2:],q[2:]))/16.)


def predict(mode,payload,z):
    if mode=="linear":
        return sum(w*f for w,f in zip(payload,linear_input(z)))
    near=sorted((distance(z,row[:-2]),row[-2],row[-1]) for row in payload)
    seen=set()
    total=weight=0.
    for d,group,label in near:
        if d>28:break
        if group in seen:continue
        seen.add(group)
        w=1/(1+.23*d)
        weight+=w
        total+=w*label/100.
        if len(seen)==9:break
    return total/(weight+4.) if len(seen)>=5 else 0.


def read(c):
    if not isinstance(c,dict) or set(c)!={"mode","data","floor"}:
        raise ValueError("Invalid local choice fields")
    mode,data,floor=c["mode"],c["data"],c["floor"]
    if (mode not in ("linear","local") or not isinstance(data,list) or type(floor) not in (int,float)
            or not isfinite(floor) or not 0<=floor<=.5):
        raise ValueError("Invalid local choice config")
    if mode=="linear":
        if len(data)!=LINEAR or any(type(w) not in (int,float) or not isfinite(w) or abs(w)>20 for w in data):
            raise ValueError("Invalid linear head")
        return mode,tuple(data),floor
    if len(data)>160 or any(not isinstance(z,list) or len(z)!=COORDS+4 or any(type(n) is not int for n in z)
            or not (0<=z[0]<len(KINDS) and 0<=z[1]<len(KINDS) and z[0]!=z[1])
            or any(abs(n)>8 for n in z[2:-2]) or not (0<=z[-2]<256 and abs(z[-1])<=160) for z in data):
        raise ValueError("Invalid local prototypes")
    return mode,tuple(map(tuple,data)),floor


class LocalChoiceBot(WinningOfferBot):
    def __init__(self,*args,offer,local_choice,collect=False):
        super().__init__(*args,offer=offer)
        self.local_choice=local_choice
        self.collect=collect
        self.choice_info=None
        self.choice_menu=()
        self.edited=-1

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.choice_info=None
        self.choice_menu=()
        mode,data,floor=self.local_choice
        if (v.turn<8 or self.edited==v.turn or not eligible(self,v,a,queued)
                or (not self.collect and not any(data))):
            return a
        self.choice_menu=tuple((b,encode(a.kind,b.kind,x)) for b,x in choice_menu(self,v,a,queued))
        if not self.choice_menu:return a
        pred,alt=max(((predict(mode,data,x),b) for b,x in self.choice_menu),
                      key=lambda r:(r[0],r[1].kind,r[1].args))
        b=alt if pred>floor and not self.collect else a
        self.choice_info=a,b,pred
        if b!=a:self.edited=v.turn
        return b


def make(seed,seat,c,collect=False):
    return LocalChoiceBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),local_choice=read(c["local_choice"]),collect=collect)


def policy(seed,seat,c):
    return make(seed,seat,c) if c.get("architecture")==ARCH else older(seed,seat,c)
