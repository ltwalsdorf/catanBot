"""Value early investment by the option to choose a build after observing income."""
from dataclasses import replace
from math import isfinite

from planning_certified_finish import advance,initial,score
from planning_joint_income import two_rolls
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from resource_tracker import change
from simulator import COSTS
from weighted_bot import position_build_objectives,build_deficit

ARCH="planning-flexible-investment-v1"
KINDS=("city","settlement","road","bank","buy","end")
MODES=("flexible","committed")


def opportunity(hand,payouts,goals):
    """Expected max vs max expected projected scoring progress on identical payouts."""
    if not goals:
        return 0.,0.
    counts=[0.]*len(goals);flex=mass=0.
    for cards,n in payouts:
        after=tuple(x+y for x,y in zip(hand,cards))
        utility=[w/(1+build_deficit(after,cost))**2 for cost,w in goals]
        for i,x in enumerate(utility):
            counts[i]+=n*x
        flex+=n*max(utility);mass+=n
    return flex/mass,max(counts)/mass


def after(v,root,a):
    if a.kind=="end":return root
    if a.kind=="buy":
        # Price the known payment only. The incumbent action score still
        # values the unseen card; do not invent its identity or next play.
        return replace(root,hand=change(root.hand,give=COSTS["buy"]),bank=change(root.bank,take=COSTS["buy"]))
    return advance(root,v.seat,v.board,a)


def worth(v,node,*,mode):
    p=v.seat
    b,r,h=node.buildings,node.roads,node.hand
    goals=tuple((COSTS[k],.7 if k=="buy" else 1.) for k,w in position_build_objectives(b,r,p)
                if (k in ("city","settlement") and w>=4.) or (k=="buy" and v.development_remaining>1))
    pay=two_rolls(v.board,b,v.robber,p)
    f,c=opportunity(h,pay,goals)
    growth=sum(n*sum(x) for x,n in pay)/(2*36**2)
    return (.86*(score(node,p)-v.scores[p])+.3*growth
            +(f if mode=="flexible" else c)-.036*max(0,sum(h)-7))


def options(bot,v,a,*,locked,mode):
    if type(locked) is not bool or mode not in MODES:
        raise ValueError("Invalid investment mode or proof lock")
    if (locked or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or
            v.offer is not None or a.kind not in KINDS or v.scores[v.seat]>=7 or max(v.scores)>=8 or v.turn>=40):
        return ()
    old=bot.score(v,a)
    if old>=100:
        return ()
    candidates=[]
    for q in v.actions:
        if q==a or q.kind not in KINDS:
            continue
        # A funded scoring build can be replaced only by another scoring build.
        if a.kind in ("city","settlement") and q.kind not in ("city","settlement"):
            continue
        s=bot.score(v,q)
        if s>=100:
            return ()
        if s>=old-2.8:
            candidates.append((q,s-old))
    if not candidates:
        return ()
    candidates.sort(key=lambda row:(-row[1],row[0].kind,row[0].args))
    root=initial(v)
    orig=worth(v,after(v,root,a),mode=mode)
    return tuple((q,g,worth(v,after(v,root,q),mode=mode)-orig) for q,g in candidates[:6])


def select(a,opts,*,weight):
    row=max(opts,key=lambda x:(x[1]+weight*x[2],x[0].kind,x[0].args),default=None)
    if row is None:return a,0.,0.
    q,g,d=row
    return (q if g+weight*d>.06 else a),g,d


def configure(d):
    if not isinstance(d,dict) or set(d)!={"weight","mode"}:
        raise ValueError("Invalid investment fields")
    m,w=d["mode"],d["weight"]
    if m not in MODES or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=8:
        raise ValueError("Invalid investment values")
    return m,w


class FlexibleInvestmentBot(WinningOfferBot):
    def __init__(self,*args,offer,flexible_investment):
        super().__init__(*args,offer=offer)
        self.flexible_investment=flexible_investment
        self.changed_turn=-1
        self.investment_info=None

    def choose(self,v):
        self.investment_info=None
        locked=bool(self.cert_queue) or self.changed_turn==v.turn
        a=super().choose(v)
        m,w=self.flexible_investment
        if not w:return a
        opts=options(self,v,a,locked=locked,mode=m)
        b,g,d=select(a,opts,weight=w)
        if opts:self.investment_info=a,b,g,d
        if a!=b:self.changed_turn=v.turn
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return FlexibleInvestmentBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),flexible_investment=configure(c["flexible_investment"]))
