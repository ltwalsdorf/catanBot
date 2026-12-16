"""Use recent exact terms as evidence about whether an ordinary quote will be accepted."""
from collections import deque
from math import exp,isfinite
from simulator import covers
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-trade-memory-v1"
FIELDS=("bias","recipient_net","requested","available_size","affordability","maker_score","responder_score",
        "recipient_history_net","recipient_history_support","same_price_history","same_price_support",
        "matching_terms_net","matching_terms_support","dominant_confirmations","dominated_refusals")
BASE=7
COARSE=11


class QuoteBook:
    """Captures the first actual response, including the responding seat on broadcasts."""
    def __init__(self):
        self.open=None
        self.turn=0
        self.rows=tuple(deque(maxlen=72) for _ in range(4))
        self.answers=set()

    def observe(self,events):
        for e in events:
            k=e.kind
            if k in ("counter","accept","reject") and self.open is not None:
                q=self.open
                who=e.data[0].maker if k=="counter" else e.data[0]
                if who!=q.maker and who not in self.answers:
                    self.rows[who].append((self.turn,q.maker,q.give,q.take,k=="accept"))
                    self.answers.add(who)
            if k in ("offer","counter"):
                self.open=e.data[0];self.answers.clear()
            if k in ("turn","trade","cancel","win"):
                self.open=None;self.answers.clear()
                if k=="turn":self.turn+=1

    def evidence(self,who,maker,give,take):
        global_hit=global_mass=price_hit=price_mass=exact_hit=exact_mass=up=down=0.
        net=sum(give)-sum(take)
        for t,p,g,h,hit in self.rows[who]:
            age=max(0,self.turn-t)
            if age>24:continue
            mass=(.87**age)*(1. if p==maker else .72)
            sign=1 if hit else -1
            global_hit+=mass*sign;global_mass+=mass
            if sum(g)-sum(h)==net:
                price_hit+=mass*sign;price_mass+=mass
            gi=sum(min(a,b) for a,b in zip(give,g))/max(sum(give),sum(g),1)
            ti=sum(min(a,b) for a,b in zip(take,h))/max(sum(take),sum(h),1)
            affinity=gi*ti
            if not affinity:continue
            exact_hit+=mass*affinity*sign;exact_mass+=mass*affinity
            if hit and covers(give,g) and covers(h,take):
                up+=mass*affinity
            if not hit and covers(g,give) and covers(take,h):
                down+=mass*affinity
        return (global_hit/(3+global_mass),global_mass/(3+global_mass),
                price_hit/(2.5+price_mass),price_mass/(2.5+price_mass),
                exact_hit/(1.25+exact_mass),exact_mass/(1.25+exact_mass),
                up/(1.25+up),down/(1.25+down))


def features(book,v,who,give,take,posterior):
    prob=sum(w for h,w in posterior.items() if covers(h,take))
    return (1.,(sum(give)-sum(take))/3,min(sum(take),4)/4,min(v.hand_sizes[who],12)/12,
            prob,v.scores[v.seat]/9,v.scores[who]/9,*book.evidence(who,v.seat,give,take))


def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","generic","scale"}:
        raise ValueError("Invalid trade-memory settings")
    w,g,s=raw["weights"],raw["generic"],raw["scale"]
    for z in (w,g):
        if not isinstance(z,list) or len(z)!=len(FIELDS) or any(
            type(x) not in (float,int) or not isfinite(x) or abs(x)>18 for x in z):
            raise ValueError("Invalid trade-memory head")
    if type(s) not in (float,int) or not isfinite(s) or not 0<=s<=4:
        raise ValueError("Invalid trade-memory scale")
    return tuple(w),tuple(g),s


def prob(w,x):
    return 1/(1+exp(-max(-30.,min(30.,sum(a*b for a,b in zip(w,x))))))


class TradeMemoryBot(WinningOfferBot):
    def __init__(self,*args,offer,memory):
        super().__init__(*args,offer=offer)
        self.memory=memory
        self.quotes=QuoteBook()
        self.memory_info=None
        self._quote_menu=None

    def observe(self,v):
        super().observe(v)
        self.quotes.observe(v.events)

    def choose(self,v):
        self.memory_info=None;self._quote_menu=None
        a=super().choose(v)
        if self._quote_menu and not self.last_certificate and not self.last_winning_quote:
            anchor,signal=self._quote_menu
            self.memory_info=(anchor,a,signal)
        return a

    def offers(self,v):
        ranked=list(super().offers(v))
        w,g,scale=self.memory
        if not scale or not ranked or v.scores[v.seat]>=8:
            yield from ranked;return
        scored=[]
        peak=max(sc for sc,_ in ranked)
        if peak<=0:yield from ranked;return
        for score,a in ranked:
            target,give,take=a.args
            if target is None or score<=0:
                scored.append((score,a,0.));continue
            x=features(self.quotes,v,target,give,take,self.beliefs(target))
            # Both learned heads adjust only menus with public recipient history;
            # the scale is capped and neither may alter replies or winning proofs.
            d=prob(w,x)-prob(g,x) if x[8]>0 else 0.
            scored.append((score*(1.+max(-.33,min(.33,scale*d))),a,d))
        if any(abs(d)>1e-10 for _,_,d in scored):
            self._quote_menu=(max(ranked,key=lambda z:z[0])[1],max(abs(d) for _,_,d in scored))
        for s,a,_ in scored:yield s,a


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return TradeMemoryBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),memory=read(c["trade_memory"]))
