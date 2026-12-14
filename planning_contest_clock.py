"""Value sites by the time a nearby rival may actually fund a settlement."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite,prod,sqrt
from board import EDGES,INCIDENT,NEIGHBORS,TOUCHES,settlement_site_open
from planning_dense_residual import eligible
from planning_joint_trade import gains
from planning_road_frontier import reachable
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS
from weighted_bot import build_deficit

ARCH="planning-contest-clock-v1"
COST=(COSTS["settlement"],tuple(x+y for x,y in zip(COSTS["road"],COSTS["settlement"])))

@lru_cache(maxsize=16384)
def payouts(rolls,lap,cost):
    """Distribution of capped gains before a rival's turn, fixed-board proxy."""
    d={(0,)*5:1.}
    for _ in range(lap):
        nxt=defaultdict(float)
        for h,w in d.items():
            for q,r in rolls:
                gain=tuple(min(c,x+y) for c,x,y in zip(cost,h,r))
                nxt[gain]+=w*q
        d=nxt
    return tuple(d.items())

def probabilities(hands,rolled,cost):
    rows=sorted(hands.items(),key=lambda x:-x[1])[:40]
    total=sum(hands.values());top=sum(w for _,w in rows)
    if not top or not total:return (0.,0.)
    a=b=0.
    for add,w in rolled:
        need=tuple(max(0,c-x) for c,x in zip(cost,add))
        a+=w*sum(q for h,q in rows if all(n<=c for n,c in zip(need,h)))/total
        b+=w*(top/total)*prod(sum(q for h,q in rows if h[k]>=n)/top for k,n in enumerate(need) if n)
    return a,b

def strategic_quality(v,i):
    expected=sum((6-abs(7-v.board.numbers[t]))/36 for t in TOUCHES[i] if v.board.numbers[t])
    return .55+expected+(.10 if any(i in (x,y) for x,y,_ in v.board.ports) else 0.)

def rates(bot,v,targets):
    qdict={}
    per_dice=gains(v.board,v.buildings,v.robber,v.bank)
    for q in range(4):
        if q==v.seat or v.buildings.count((q,1))>=5:continue
        details=dict(reachable(v.buildings,v.roads,q,1))
        seen=set(details)&targets
        if not seen:continue
        belief=bot.beliefs(q)
        if not belief:continue
        n=(q-v.seat)%4
        rolls=tuple((w,ps[q]) for w,ps in per_dice)
        for d in (0,1):
            group=set(i for i in seen if details[i]==d)
            if not group:continue
            a,b=probabilities(belief,payouts(rolls,n,COST[d]),COST[d])
            # Funding is necessary, not a prediction that this is the chosen
            # branch. Discount alternate targets and extra required moves.
            factor=(1. if n==1 else .87 if n==2 else .75)*(1. if d==0 else .52)
            factor*=min(1.,1.5/sqrt(len(details)))
            for i in group:
                r=qdict.setdefault(i,[0.,0.])
                r[0]+=a*factor;r[1]+=b*factor
    return qdict

def options(bot,v,a):
    base=bot.score(v,a)
    if base>=100:return ()
    other=[]
    for b in v.actions:
        if b.kind!=a.kind or b==a:continue
        s=bot.score(v,b)
        if s>=100:return ()
        if s>=base-1.9:other.append((s-base,b))
    if not other:return ()
    menu=[(0.,a),*sorted(other,key=lambda r:-r[0])[:5]]
    targets=set();rows=[]
    for gap,b in menu:
        if a.kind=="settlement":
            begin=b.args[0]
            nodes=tuple(i for i in (begin,*NEIGHBORS[begin]) if settlement_site_open(v.buildings,i))
        else:
            if v.buildings.count((v.seat,1))>=5:return ()
            nodes=tuple(i for i in EDGES[b.args[0]] if settlement_site_open(v.buildings,i)
                        and not any(v.roads[e]==v.seat for e in INCIDENT[i]))
        targets.update(nodes);rows.append((gap,b,nodes))
    if not targets:return ()
    odds=rates(bot,v,targets)
    if not odds:return ()
    own_deficit=build_deficit(tuple(max(0,x-y) for x,y in zip(v.hand,COSTS["road"])),COSTS["settlement"])
    def benefit(nodes,which):
        terms=[strategic_quality(v,i)*min(1.,odds.get(i,(0.,0.))[which]) for i in nodes]
        if a.kind=="settlement":return max(terms,default=0.)
        return -max(terms,default=0.)*min(.85,.30+.18*own_deficit)
    return tuple((gap,b,benefit(nodes,0),benefit(nodes,1)) for gap,b,nodes in rows)

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"joint","scale","floor"} or type(raw["joint"]) is not bool:
        raise ValueError("Invalid contest clock")
    s,f=raw["scale"],raw["floor"]
    if any(type(q) not in (int,float) or not isfinite(q) for q in (s,f)) or not 0<=s<=7 or not 0<=f<=.5:
        raise ValueError("Invalid contest clock ranges")
    return raw["joint"],s,f

class ContestClockBot(WinningOfferBot):
    def __init__(self,*args,offer,clock):
        super().__init__(*args,offer=offer)
        self.clock=clock
        self.contest_info=None
        self.contest_turn=None
    def choose(self,v):
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.contest_info=None
        if self.contest_turn==v.turn or a.kind not in ("road","settlement") or not eligible(self,v,a,locked):
            return a
        rows=options(self,v,a)
        if not rows:return a
        joint,scale,floor=self.clock
        def choose(i):
            best=max(((r[0]+scale*(r[i]-rows[0][i]),r[1]) for r in rows[1:]),key=lambda t:t[0])
            return (best[1] if best[0]>floor else a),best[0]
        j,g=choose(2);m,h=choose(3)
        b=j if joint else m
        if b!=a:self.contest_turn=v.turn
        contrast=max(abs((r[2]-r[3])-(rows[0][2]-rows[0][3])) for r in rows[1:])
        self.contest_info=(a,b,j,m,g,h,contrast)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return ContestClockBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),clock=configure(cfg["contest_clock"]))
