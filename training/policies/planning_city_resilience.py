"""Prefer close construction choices that remain productive when one tile is blocked."""
from functools import lru_cache
from math import isfinite, sqrt
from board import TOUCHES
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-city-resilience-v1"
FEATURES=("surviving_pips","balanced_survival","number_spread","growth_survival","clear_pips")

@lru_cache(maxsize=4096)
def levels(board,buildings):
    out=[[0]*4 for _ in board.numbers]
    for site,b in enumerate(buildings):
        if b is None:continue
        s,n=b
        for tile in TOUCHES[site]:
            out[tile][s]+=n
    return tuple(tuple(x) for x in out)

def metrics(board,tiles,robber,seat,points):
    """Compare production under mutually exclusive single-tile robber locations.

    The current robber is one component of the forecast, not an additional
    outage. Future pressure is a heuristic using public tile ownership/points.
    """
    expected=balance=spread=growth=0.
    weighted=[]
    for tile,(number,holders) in enumerate(zip(board.numbers,tiles)):
        if not number or not holders[seat]:continue
        pip=6-abs(7-number)
        opposition=sum(n*(1+.14*(points[p]-4)) for p,n in enumerate(holders) if p!=seat)
        mass=pip*holders[seat]/(1+.36*opposition)
        weighted.append((tile,mass))
    total=sum(w for _,w in weighted)
    # Some future robbers hit rivals or a harmless hex.
    locations=[(-1,.29),(robber,.25)]
    if total:
        locations.extend((t,.46*w/total) for t,w in weighted)
    else:
        locations.append((-1,.46))
    clear=sum((6-abs(7-board.numbers[t]))*tiles[t][seat] for t,w in weighted)
    for blocked,p in locations:
        rates=[0.]*5
        mass_by_roll=[0]*13
        for t,_ in weighted:
            if t==blocked:continue
            n=board.numbers[t]
            amount=tiles[t][seat]
            rates[board.resources[t]]+=(6-abs(7-n))*amount
            mass_by_roll[n]+=amount
        expected+=p*sum(rates)
        balance+=p*sum(sqrt(x) for x in rates)
        spread+=p*sum(6-abs(7-n) for n in range(2,13) if mass_by_roll[n])
        # Harmonic-like scarcity signal, capped so stacking ore on one number
        # does not look equivalent to a diversified grain/ore portfolio.
        growth+=p*(sqrt((1+rates[3])*(1+rates[4]))-1)
    return expected/5,balance,spread/5,growth/3,clear/5

def valid(c):
    if not isinstance(c,dict) or set(c)!={"strength","weights","max_gap","same_kind"}:
        raise ValueError("Invalid city resilience settings")
    strength,w,gap,same=(c[k] for k in ("strength","weights","max_gap","same_kind"))
    if (type(strength) not in (int,float) or not isfinite(strength) or not 0<=strength<=12 or
        not isinstance(w,list) or len(w)!=len(FEATURES) or
        any(type(x) not in (int,float) or not isfinite(x) or not -3<=x<=3 for x in w) or
        type(gap) not in (int,float) or not 0<=gap<=9 or type(same) is not bool):
        raise ValueError("Invalid construction resilience coefficient")
    return strength,tuple(w),gap,same


def candidates(bot,v,a,max_gap,same):
    if v.phase!="main" or v.offer is not None or a.kind not in ("city","settlement") or v.scores[v.seat]>=8:
        return ()
    orig=bot.score(v,a)
    if orig>=100:return ()
    out=[(a,orig)]
    for b in v.actions:
        if b==a or b.kind not in ("city","settlement") or (same and b.kind!=a.kind):continue
        rank=bot.score(v,b)
        if rank<100 and orig-rank<=max_gap:out.append((b,rank))
    return tuple(out) if len(out)>1 else ()


def forecast(v,action):
    s=v.seat
    out=list(levels(v.board,v.buildings))
    for tile in TOUCHES[action.args[0]]:
        row=list(out[tile]);row[s]+=1;out[tile]=tuple(row)
    return metrics(v.board,out,v.robber,s,v.scores)


class ResilienceBot(WinningOfferBot):
    def __init__(self,*args,offer,resilience):
        super().__init__(*args,offer=offer)
        self.resilience=resilience
        self.exposed=0
        self.last_resilience=()

    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.last_resilience=()
        k,w,gap,same=self.resilience
        if queued or self.last_certificate or self.last_winning_quote:return a
        options=candidates(self,v,a,gap,same)
        if not options:return a
        self.exposed+=1
        def score(row):
            b,z=row
            return z+k*sum(x*y for x,y in zip(forecast(v,b),w))
        b,z=max(options,key=score)
        if a!=b:self.last_resilience=(a,b)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return ResilienceBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),resilience=valid(cfg["city_resilience"]))
