"""Tiny trained message-passing network over public Catan intersections."""
from functools import lru_cache
from math import isfinite,tanh
from board import EDGES,INCIDENT,NEIGHBORS,POINTS,TOUCHES,settlement_site_open
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_trade_defense import active_seat

WIDTH=8
INPUTS=25
HEADS=4

@lru_cache(maxsize=160)
def map_features(board,robber):
    ports=[(0,)*6 for _ in POINTS]
    for i,j,r in board.ports:
        mark=tuple(int(k==(5 if r is None else r)) for k in range(6))
        ports[i]=ports[j]=mark
    out=[]
    for v in range(len(POINTS)):
        pips=[0.]*5
        for t in TOUCHES[v]:
            r=board.resources[t]
            if r is not None and t!=robber:pips[r]+=(6-abs(7-board.numbers[t]))/10
        out.append((tuple(pips),ports[v]))
    return tuple(out)


def public_graph(v):
    seat=v.seat
    static=map_features(v.board,v.robber)
    income=[0.]*5
    for i,b in enumerate(v.buildings):
        if b and b[0]==seat:
            for k,x in enumerate(static[i][0]):income[k]+=x*b[1]
    x=[];a=[]
    for i,(pips,port) in enumerate(static):
        owner=v.buildings[i]
        own=float(owner is not None and owner[0]==seat)
        rival=float(owner is not None and owner[0]!=seat)
        roads=[v.roads[e] for e in INCIDENT[i]]
        own_roads=sum(k==seat for k in roads)
        rival_roads=sum(k is not None and k!=seat for k in roads)
        row=[1.5 if k==seat else 1. if k is None else .28 for k in roads]
        a.append(tuple(w/sum(row) for w in row))
        x.append((*pips,*(p/(1+2.5*h) for p,h in zip(pips,income)),*port,
                  own,rival,float(owner is not None and owner[1]==2),
                  float(settlement_site_open(v.buildings,i)),len(roads)/3,
                  own_roads/3,rival_roads/3,len(TOUCHES[i])/3,min(1.,sum(pips)/1.5)))
    return tuple(x),tuple(a)


def action_nodes(a):
    return (a.args[0],)*2 if a.kind=="settlement" else EDGES[a.args[0]]


def group(v,a):
    if v.phase=="setup_settlement":return int(any(b and b[0]==v.seat for b in v.buildings))
    if v.phase=="setup_road":return 2
    return 3


def pool(bot,v,anchor):
    if (anchor.kind not in ("settlement","road") or active_seat(v)!=v.seat or v.offer or
        (not v.phase.startswith("setup") and not(v.phase=="main" and v.turn<=24))):
        # Setup follows the snake, not active_seat(turn % four).
        if v.phase not in ("setup_settlement","setup_road") or anchor.kind not in ("settlement","road"):
            return ()
    others=[a for a in v.actions if a.kind==anchor.kind and a!=anchor]
    if not others:return ()
    base=bot.score(v,anchor)
    rows=[(a,bot.score(v,a)-base) for a in others]
    rows.sort(key=lambda t:-t[1])
    guard=2.8 if anchor.kind=="settlement" else 3.2
    return tuple((a,max(-3.,min(3.,d))/3.) for a,d in rows[:6 if anchor.kind=="settlement" else 5] if d>=-guard)


def dot(x,y):return sum(a*b for a,b in zip(x,y))


def embed(x,aw,w,mp):
    start=[[tanh(dot(z,col)+b) for col,b in zip(w["w0"],w["b0"])] for z in x]
    out=[]
    for i,row in enumerate(start):
        if mp:
            nbr=[sum(start[u][h]*p for u,p in zip(NEIGHBORS[i],aw[i])) for h in range(WIDTH)]
            out.append(tuple(tanh(dot(row,c)+dot(nbr,d)+b) for c,d,b in zip(w["self"],w["msg"],w["b1"])))
        else:
            out.append(tuple(tanh(dot(row,c)+b) for c,b in zip(w["self"],w["b1"])))
    return out


def value(h,w,mode,anchor,candidate,base):
    i,j=action_nodes(anchor);k,l=action_nodes(candidate)
    return .5*sum(w["head"][mode][d]*(h[k][d]+h[l][d]-h[i][d]-h[j][d]) for d in range(WIDTH))+w["base"][mode]*base


def read_graph(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"network","messages","floor","early","kinds"}:
        raise ValueError("Invalid graph residual checkpoint")
    w,m,f,e,k=(cfg[x] for x in ("network","messages","floor","early","kinds"))
    if not isinstance(w,dict) or set(w)!={"w0","b0","self","msg","b1","head","base"}:
        raise ValueError("Invalid graph tensor names")
    def vec(v,n):
        return isinstance(v,list) and len(v)==n and all(type(d) in (float,int) and isfinite(d) and abs(d)<=12 for d in v)
    for key,n,dim in (("w0",WIDTH,INPUTS),("self",WIDTH,WIDTH),("msg",WIDTH,WIDTH),("head",HEADS,WIDTH)):
        if not isinstance(w[key],list) or len(w[key])!=n or not all(vec(v,dim) for v in w[key]):
            raise ValueError("Invalid graph tensor shape "+key)
    if (not vec(w["b0"],WIDTH) or not vec(w["b1"],WIDTH) or not vec(w["base"],HEADS) or type(m) is not bool
        or type(e) is not bool or type(f) not in (float,int) or not isfinite(f) or not 0<=f<=.5
        or k not in ("both","settlement","road")):
        raise ValueError("Invalid graph limits")
    return w,m,f,e,k


class GraphResidualBot(WinningOfferBot):
    def __init__(self,*args,offer,graph_residual):
        super().__init__(*args,offer=offer)
        self.graph,self.messages,self.graph_floor,self.early_graph,self.graph_kinds=graph_residual
    def choose(self,v):
        queued=bool(self.cert_queue)
        a=super().choose(v)
        self.last_graph_override=()
        if queued or self.last_certificate or (not self.early_graph and v.phase=="main"):
            return a
        if self.graph_kinds!="both" and self.graph_kinds!=a.kind:return a
        options=pool(self,v,a)
        if not options:return a
        h=embed(*public_graph(v),self.graph,self.messages)
        g=group(v,a)
        rated=sorted(((value(h,self.graph,g,a,t,d),t,d) for t,d in options),key=lambda z:-z[0])
        pred,t,d=rated[0]
        if pred<=self.graph_floor:return a
        self.last_graph_override=(a,t,pred,d)
        return t


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-graph-residual-v1":return older(seed,seat,cfg)
    return GraphResidualBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),graph_residual=read_graph(cfg["graph_residual"]))
