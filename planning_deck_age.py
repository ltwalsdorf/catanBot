"""Estimate the next hidden point draw using only public purchase and play ages."""
from math import comb,exp,isfinite
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS


ARCH="planning-deck-age-v1"
BUY=Action("buy")


class PurchaseLedger:
    def __init__(self):
        self.turn=0
        self.slots=[[] for _ in range(4)]
        self.valid=True

    def observe(self,events):
        for e in events:
            if e.kind=="turn":self.turn+=1
            elif e.kind=="buy":self.slots[e.data[0]].append(self.turn)
            elif e.kind=="development":
                old=self.slots[e.data[0]]
                if old and old[0]<self.turn:old.pop(0)
                else:self.valid=False

    def snapshot(self,v):
        if not self.valid or self.turn!=v.turn or tuple(map(len,self.slots))!=v.development_sizes:
            return None
        ages=tuple(sorted(min(5,(v.turn-t)//4) for i,row in enumerate(self.slots)
                          if i!=v.seat for t in row))
        k=5-sum(card=="point" for card,_ in v.development)
        d=v.development_remaining
        if d<=0 or not 0<=k<=d+len(ages):return None
        return d,k,ages


def probability(d,k,ages,intercept,slope):
    """Fixed #VP cards; exchangeable deck slots and weighted unknown hand slots."""
    if not 0<=k<=d+len(ages) or d<=0:
        raise ValueError("Invalid unseen development pool")
    if not k:return 0.
    if slope==intercept==0:return k/(d+len(ages))
    # Polynomial coefficients sum all distinct weighted point assignments.
    coeff=[1.]+[0.]*k
    for age in ages:
        weight=exp(intercept+slope*age)
        for j in range(k,0,-1):
            coeff[j]+=weight*coeff[j-1]
    masses=[comb(d,k-j)*coeff[j] if 0<=k-j<=d else 0. for j in range(k+1)]
    return sum((k-j)*w for j,w in enumerate(masses))/(sum(masses)*d)


def configure(c):
    if not isinstance(c,dict) or set(c)!={"intercept","slope","gain"}:
        raise ValueError("Invalid deck age fields")
    t=tuple(c[k] for k in ("intercept","slope","gain"))
    if any(type(x) not in (int,float) or not isfinite(x) for x in t) or not -2<=t[0]<=2 or not 0<=t[1]<=1 or not 0<=t[2]<=8:
        raise ValueError("Invalid deck age values")
    return t


class DeckAgeBot(WinningOfferBot):
    def __init__(self,*args,offer,age):
        super().__init__(*args,offer=offer)
        self.age=age
        self.ledger=PurchaseLedger()
        self.age_info=None
        self.edited_turn=-1

    def observe(self,v):
        super().observe(v)
        self.ledger.observe(v.events)

    def choose(self,v):
        self.age_info=None
        locked=bool(self.cert_queue) or self.edited_turn==v.turn
        a=super().choose(v)
        if (locked or self.last_certificate or self.last_winning_quote or v.offer is not None
                or v.phase!="main" or max(v.scores)>=9 or BUY not in v.actions
                or a.kind not in ("buy","road","bank","end")):
            return a
        p=self.ledger.snapshot(v)
        if p is None:return a
        b,s,g=self.age
        shift=g*(probability(*p,b,s)-probability(*p,0.,0.))
        alternatives=[(self.score(v,x),x) for x in v.actions if x.kind in ("end","road","bank")]
        if not alternatives:return a
        alt_score,other=max(alternatives,key=lambda z:z[0]) if a==BUY else (self.score(v,a),a)
        buy_score=self.score(v,BUY)
        if max(alt_score,buy_score)>=100:return a
        move=a
        if a==BUY and shift<0 and buy_score+shift<alt_score-.035:move=other
        if a!=BUY and shift>0 and buy_score+shift>alt_score+.035:move=BUY
        self.age_info=(a,move,shift)
        if move!=a:self.edited_turn=v.turn
        return move


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return DeckAgeBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),age=configure(c["deck_age"]))
