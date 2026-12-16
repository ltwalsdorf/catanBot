"""Score road networks by the shared cost of reaching two compatible settlements."""
from functools import lru_cache
from itertools import combinations
from math import isfinite

from board import EDGES,INCIDENT,NEIGHBORS,TOUCHES,settlement_site_open
from planning_winning_offer import (WinningOfferBot, parameters, policy as previous,
    read_cards, read_commit, read_counter, read_defense, read_monopoly, read_offer,
    read_premium, read_snake)
from simulator import longest_road

ARCH="planning-shared-corridor-v1"
DEPTH=2
DISCOUNT=(1.,.62,.39,.24,.15)


def settings(raw):
    if not isinstance(raw,dict) or set(raw)!={"shared","weight"}:
        raise ValueError("Invalid shared corridor checkpoint")
    s,w=raw["shared"],raw["weight"]
    if type(s) is not bool or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=8:
        raise ValueError("Invalid shared corridor values")
    return s,w


def replace(r,e,p):
    return r[:e]+(p,)+r[e+1:]


@lru_cache(maxsize=10000)
def paths(b,r,p):
    """All zero-, one-, and two-new-edge paths from extendable owned roots."""
    roots={i for i,x in enumerate(b) if x and x[0]==p}
    roots.update(i for e,o in enumerate(r) if o==p for i in EDGES[e] if b[i] is None)
    open_={i for i in range(len(b)) if settlement_site_open(b,i)}
    stock=15-r.count(p)
    menus={}
    def walk(v,used,depth):
        if v in open_:
            menus.setdefault(v,set()).add(used)
        if not depth:
            return
        for e in INCIDENT[v]:
            if r[e] is not None or used&(1<<e):
                continue
            i,j=EDGES[e];n=j if i==v else i
            if b[n] is None:
                walk(n,used|(1<<e),depth-1)
    for i in sorted(roots):
        walk(i,0,min(stock,DEPTH))
    return tuple((i,tuple(sorted(e for e in es if not any(e!=f and e&f==f for f in es))))
                 for i,es in sorted(menus.items()))


@lru_cache(maxsize=1500)
def qualities(board):
    ports={i for a,b,_ in board.ports for i in (a,b)}
    return tuple(.25+sum(6-abs(7-board.numbers[t]) for t in ts if board.numbers[t])/14.
                 +.08*(i in ports) for i,ts in enumerate(TOUCHES))


def union_cost(a,b):
    return min((x|y).bit_count() for x in a for y in b)


def portfolio(menu,q,stock,pieces,shared):
    if not menu or pieces<1:return 0.
    entries=[(i,es,min(e.bit_count() for e in es)) for i,es in menu]
    best=max(q[i]*DISCOUNT[d] for i,_,d in entries)
    if pieces<2:return best
    for (i,es,d),(j,fs,k) in combinations(entries,2):
        if j in NEIGHBORS[i]:continue
        cost=union_cost(es,fs) if shared else d+k
        if cost<=stock:
            # Price the better early site, then the option to stage another site
            # using the same legal infrastructure. The second is not a promise to build.
            head=max(q[i]*DISCOUNT[d],q[j]*DISCOUNT[k])
            best=max(best,head+.53*min(q[i],q[j])*DISCOUNT[cost])
    return best


class SharedCorridorBot(WinningOfferBot):
    def __init__(self,*args,offer,shared_corridor):
        super().__init__(*args,offer=offer)
        self.shared_corridor=shared_corridor
        self.corridor_info=None

    def choose(self,v):
        self.corridor_info=None
        lock=bool(self.cert_queue)
        a=super().choose(v)
        shared,weight=self.shared_corridor
        p=v.seat
        if (not weight or lock or self.last_certificate or self.last_winning_quote
                or v.phase!="main" or v.offer is not None or v.scores[p]>7 or a.kind not in ("road","end")):
            return a
        pieces=5-v.buildings.count((p,1))
        if pieces<2:return a
        roads=[x for x in v.actions if x.kind=="road" and x!=a]
        if not roads:return a
        length=tuple(longest_road(v.buildings,v.roads,i) for i in range(4))
        ref=self.score(v,a,length)
        if ref>=100:return a
        q=qualities(v.board)
        def value(x):
            r=v.roads if x.kind=="end" else replace(v.roads,x.args[0],p)
            return portfolio(paths(v.buildings,r,p),q,15-r.count(p),pieces,shared)
        old=value(a)
        best=(.05,a)
        ranked=sorted(((self.score(v,x,length),x) for x in roads),
                      key=lambda z:(-z[0],z[1].args))[:8]
        for score,x in ranked:
            if not ref-2.4<=score<100:continue
            d=value(x)-old
            z=score-ref+weight*d
            if d>0 and z>best[0]:
                best=(z,x)
        self.corridor_info=(a,best[1])
        return best[1]


def policy(seed,seat,model):
    if model.get("architecture")!=ARCH:
        return previous(seed,seat,model)
    return SharedCorridorBot(seed,seat,parameters(model["parameters"]),read_snake(model["snake"]),
        read_cards(model["cards"]),read_counter(model["counteroffer"]),read_monopoly(model["monopoly"]),
        read_premium(model["trade_premium"]),read_defense(model["trade_defense"]),
        read_commit(model["commit_finish"]),offer=read_offer(model["winning_offer"]),
        shared_corridor=settings(model["shared_corridor"]))
