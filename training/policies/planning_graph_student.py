"""Public-board imitation residual for same-kind geometry decisions."""
from math import isfinite, tanh
from board import EDGES, INCIDENT
from planning_graph_residual import public_graph
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH="planning-graph-student-v1"
KINDS=("road","settlement","city")
WIDTH=12
NODE=25
DIM=NODE*5+12
CHANNELS=("free","own","rival")


def menu(bot,v,a,locked=False):
    if (locked or bot.last_certificate or bot.last_winning_quote or a.kind not in KINDS or v.offer is not None
        or (v.phase not in ("setup_settlement","setup_road") and
            (v.phase!="main" or active_seat(v)!=v.seat or max(v.scores)>=9))):
        return ()
    rest=[b for b in v.actions if b.kind==a.kind and b!=a]
    if not rest:return ()
    anchor=bot.score(v,a)
    if anchor>=100:return ()
    ranked=sorted(((bot.score(v,b)-anchor,b) for b in rest),key=lambda t:-t[0])
    if any(anchor+gap>=100 for gap,_ in ranked):return ()
    return tuple(ranked)


def endpoints(a):
    return EDGES[a.args[0]] if a.kind=="road" else (a.args[0],a.args[0])


def context(v):
    x,_=public_graph(v)
    return x, (*tuple(min(n,8)/8 for n in v.hand),
               float(v.phase.startswith("setup")),min(v.turn/100,1.6),
               v.scores[v.seat]/10,max(v.scores)/10)


def vector(v,a,ctx):
    x,g=ctx
    i,j=endpoints(a)
    # Road endpoints are unordered; the neighboring edge classes distinguish
    # reachable extensions and rival obstructions without using any hidden cards.
    def messages(origin,exclude):
        buckets=[[],[],[]]
        for e in INCIDENT[origin]:
            u,w=EDGES[e]
            q=w if u==origin else u
            if q==exclude:continue
            owner=v.roads[e]
            buckets[0 if owner is None else 1 if owner==v.seat else 2].append(x[q])
        return tuple(tuple(sum(row[k] for row in b)/3 for k in range(NODE)) for b in buckets)
    us,vs=messages(i,j),messages(j,i)
    row=(*(0.5*(p+q) for p,q in zip(x[i],x[j])),
         *(abs(p-q) for p,q in zip(x[i],x[j])),
         *(0.5*(p+q) for left,right in zip(us,vs) for p,q in zip(left,right)),
         *g,*(float(a.kind==k) for k in KINDS))
    assert len(row)==DIM
    return row


def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"w","b","out","messages","mix","floor","guard"}:
        raise ValueError("Invalid graph student")
    def seq(x,n):return isinstance(x,list) and len(x)==n and all(type(z) in (float,int) and isfinite(z) and abs(z)<=40 for z in x)
    if (not isinstance(raw["w"],list) or len(raw["w"])!=WIDTH or not all(seq(row,DIM) for row in raw["w"])
        or not seq(raw["b"],WIDTH) or not seq(raw["out"],WIDTH) or type(raw["messages"]) is not bool
        or not seq([raw[k] for k in ("mix","floor","guard")],3) or not 0<=raw["mix"]<=5
        or not 0<=raw["floor"]<=1 or not 0<raw["guard"]<=5):
        raise ValueError("Invalid graph student parameters")
    return raw


def value(pack,x):
    if not pack["messages"]:x=(*x[:NODE*2],*(0.,)*(NODE*3),*x[NODE*5:])
    return sum(v*tanh(b+sum(w*z for w,z in zip(row,x))) for v,b,row in zip(pack["out"],pack["b"],pack["w"]))


class GraphStudentBot(WinningOfferBot):
    def __init__(self,*args,offer,student):
        super().__init__(*args,offer=offer)
        self.student=student
        self.student_info=None
        self.student_off=False

    def choose(self,v):
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.student_info=None
        s=self.student
        if self.student_off or not s["mix"]:return a
        pool=[(gap,b) for gap,b in menu(self,v,a,locked) if gap>=-s["guard"]][:5]
        if not pool:return a
        ctx=context(v)
        base=value(s,vector(v,a,ctx))
        gain,b=max(((gap+s["mix"]*(value(s,vector(v,b,ctx))-base),b) for gap,b in pool),key=lambda row:row[0])
        if gain<=s["floor"]:b=a
        self.student_info=(a,b,gain,len(pool))
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return GraphStudentBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),student=read(cfg["graph_student"]))
