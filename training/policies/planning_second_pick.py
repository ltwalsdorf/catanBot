"""Learn remaining value of the second settlement after observing the first road."""
from math import isfinite
from board import EDGES, INCIDENT, NEIGHBORS, TOUCHES
from planning_snake import board_features, pair_value
from planning_road_frontier import reachable
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer
from simulator import bundle

ARCH="planning-second-pick-v1"
DIMENSIONS=("base_margin","weighted_pair","pips","engine","construction","number_spread","tile_redundancy",
            "launch_count","launch_wood_brick","launch_ore_grain","launch_development","launch_wool_grain",
            "remaining_first_road","best_new_road","overlap_new_road","safe_new_road","port_liquidity",
            "seat_first","seat_last","early_seat_launch","late_seat_road")


def metrics(v,site,orig,snake,profiles):
    p=v.seat
    a,d,ports=profiles[orig]
    b,e,other_ports=profiles[site]
    total=[x+y for x,y in zip(a,b)]
    wood,brick,wool,grain,ore=total
    launch=bundle([v.board.resources[i] for i in TOUCHES[site] if v.board.resources[i] is not None])
    buildings=v.buildings[:site]+((p,1),)+v.buildings[site+1:]
    first=dict(reachable(buildings,v.roads,p,2))
    opp={t for j in range(4) if j!=p for t,d0 in reachable(buildings,v.roads,j,1)}
    def quality(t):
        r,c,h=profiles[t]
        return (sum(r)+sum(1.7 for j,n in enumerate(r) if n and total[j]<=3)+1.45*bool(h))/14
    old=max((quality(t)/(1+.62*d0) for t,d0 in first.items() if d0<=2),default=0.)
    route=[]
    for edge in INCIDENT[site]:
        if v.roads[edge] is not None:continue
        rr=v.roads[:edge]+(p,)+v.roads[edge+1:]
        reach=dict(reachable(buildings,rr,p,2))
        exclusive=[(t,d0) for t,d0 in reach.items() if d0<first.get(t,3)]
        best=max((quality(t)/(1+.62*d0) for t,d0 in exclusive),default=0.)
        rival=max((quality(t)/(1+.62*d0) for t,d0 in exclusive if not set((t,*NEIGHBORS[t]))&opp),default=0.)
        overlap=sum(t in first for t,_ in exclusive)/6
        route.append((best,rival,overlap))
    road=max(route,default=(0.,0.,0.))
    return (pair_value(profiles,orig,site,snake)/8,
            sum(total)/28,min(wool,grain,ore)/9,min(wood,brick,wool,grain)/7,
            sum(bool(x+y) for x,y in zip(d,e))/8,len(set(TOUCHES[orig])&set(TOUCHES[site]))/3,
            sum(launch)/3,min(launch[:2]),min(launch[3:]),min(launch[2:]),min(launch[2:4]),
            old,road[0],road[2],road[1],
            max(((sum(total)/3 if t is None else total[t]/2)/10 for t in (*ports,*other_ports)),default=0.))


def options(bot,v,base):
    if v.phase!="setup_settlement" or base.kind!="settlement":
        return ()
    own=[i for i,b in enumerate(v.buildings) if b and b[0]==v.seat]
    if len(own)!=1:return ()
    p=board_features(v.board)
    orig=own[0]
    snake=bot.lookahead
    def legacy(a):
        return bot.score(v,a)+snake.forecast*pair_value(p,orig,a.args[0],snake)
    v0=legacy(base)
    x=metrics(v,base.args[0],orig,snake,p)
    out=[]
    for a,score in sorted(((a,legacy(a)) for a in v.actions if a.kind=="settlement" and a!=base),
                         key=lambda z:(-z[1],z[0].args))[:6]:
        if score<v0-2.25:continue
        y=metrics(v,a.args[0],orig,snake,p)
        d=tuple(n-m for n,m in zip(y,x))
        early=(3-v.seat)/3
        data=(max(-1,(score-v0)/2.25),*d,
              d[6]*float(v.seat==0),d[12]*float(v.seat==3),
              early*(.5*d[7]+.5*d[10]),(1-early)*d[12])
        out.append((a,data))
    return tuple(out)


def read(c):
    if not isinstance(c,dict) or set(c)!={"weights","floor"}:
        raise ValueError("Invalid second pick pack")
    w,f=c["weights"],c["floor"]
    if (not isinstance(w,list) or len(w)!=len(DIMENSIONS) or
        any(type(x) not in (int,float) or not isfinite(x) or abs(x)>16 for x in w) or
        type(f) not in (int,float) or not isfinite(f) or not 0<=f<=1):
        raise ValueError("Invalid second pick weights")
    return tuple(w),f


class SecondPickBot(WinningOfferBot):
    def __init__(self,*a,second_pick,**kw):
        super().__init__(*a,**kw)
        self.second_pick=second_pick

    def choose(self,v):
        a=super().choose(v)
        self.last_second_pick=()
        w,f=self.second_pick
        if not any(w):return a
        rows=options(self,v,a)
        if not rows:return a
        def value(y):
            return sum(x*z for x,z in zip(w,y[1]))
        best=max(rows,key=value)
        gain=value(best)
        if gain>f:
            self.last_second_pick=(a,best[0],gain)
            return best[0]
        return a


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return SecondPickBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),read_cards(c["cards"]),
        read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),read_premium(c["trade_premium"]),
        read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),offer=read_offer(c["winning_offer"]),
        second_pick=read(c["second_pick"]))
