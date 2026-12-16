"""Value robber moves by which production and trade bottlenecks they create."""
from functools import lru_cache
from math import isfinite

from board import INCIDENT, NEIGHBORS, TILES
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, policy as older, parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,bank_rate

ARCH="planning-robber-market-v1"
KINDS=("city","settlement","buy","road")
FEATURES=("bias","heuristic_gap","own_income","leader_income_denied","other_income_denied",
          "own_unreplaceable","leader_unreplaceable_denied","other_unreplaceable_denied",
          "own_goal_liquidity","leader_goal_liquidity_denied","other_goal_liquidity_denied",
          "own_port_surplus","leader_port_surplus_denied","other_port_surplus_denied",
          "own_steal_value","leader_steal_denial","market_locked","switch_victim",
          "block_leader","same_tile","early","lead_context","robber_pressure",
          "own_after_liquidity","rival_after_liquidity")

@lru_cache(maxsize=4096)
def footprint(board,buildings):
    result=[]
    for t,sites in enumerate(TILES):
        rows=[[0.]*5 for _ in range(4)]
        number=board.numbers[t]
        if number:
            r=board.resources[t];mass=(6-abs(7-number))/36
            for i in sites:
                if b:=buildings[i]:rows[b[0]][r]+=b[1]*mass
        result.append(tuple(tuple(row) for row in rows))
    gross=tuple(tuple(sum(tile[s][r] for tile in result) for r in range(5)) for s in range(4))
    return tuple(result),gross

@lru_cache(maxsize=4096)
def objectives(buildings,roads,deck):
    data=[]
    for s in range(4):
        city=buildings.count((s,1))>0 and buildings.count((s,2))<4
        settlement=buildings.count((s,1))<5 and any(b is None and
            all(buildings[n] is None for n in NEIGHBORS[i]) and any(roads[e]==s for e in INCIDENT[i])
            for i,b in enumerate(buildings))
        data.append(tuple((k,w) for k,w,on in zip(KINDS,(1.,1.12,.46,.25),
            (city,settlement,deck,roads.count(s)<15)) if on))
    return tuple(data)

def options(bot,v,anchor):
    if v.phase!="robber" or anchor.kind!="robber":return ()
    s=v.seat
    top=max(v.scores[p] for p in range(4) if p!=s)
    leaders=tuple(p for p in range(4) if p!=s and v.scores[p]==top)
    ft,gross=footprint(v.board,v.buildings)
    goals=objectives(v.buildings,v.roads,bool(v.development_remaining))
    opts=tuple(a for a in v.actions if a.kind=="robber")
    hand=tuple(v.hand if p==s else bot._expected(p) for p in range(4))
    rates=tuple(tuple(bank_rate(v.board.ports,v.buildings,p,r) for r in range(5)) for p in range(4))
    oldtile=anchor.args[0]
    # One unit's release from a hand matters most to the nearest attainable recipes.
    def priorities(p,h):
        deficits=tuple((k,w,sum(max(0.,c-n) for c,n in zip(COSTS[k],h))) for k,w in goals[p])
        return tuple(max((max(0.,min(1.,COSTS[k][r]-h[r]+.25))*w/(1+d*.6)
             for k,w,d in deficits),default=0.) for r in range(5))
    need=tuple(priorities(p,hand[p]) for p in range(4))
    def role(values):
        return (values[s],sum(values[p] for p in leaders)/len(leaders),
                sum(values[p] for p in range(4) if p!=s and p not in leaders)/max(1,3-len(leaders)))
    def summary(t):
        flow=tuple(tuple(max(0.,gross[p][r]-ft[t][p][r]) for r in range(5)) for p in range(4))
        inc=[];rare=[];liquid=[];ports=[]
        for p in range(4):
            # Rival surplus is discounted: more in the economy is not the same as an accepted offer.
            others=tuple(sum(max(0.,flow[q][r]-.075)*(1.2 if q not in leaders else .82)
                             for q in range(4) if q!=p) for r in range(5))
            surplus=tuple(max(0.,flow[p][r]-.06-.12*need[p][r])/rates[p][r] for r in range(5))
            credit=sum(surplus)
            inc.append(sum(flow[p]))
            rare.append(sum(flow[p][r]*need[p][r]/(1+4*flow[p][r]+1.6*others[r]) for r in range(5)))
            attainable=tuple(flow[p][r]+.22*others[r]+(.22*credit if v.bank[r] else 0)
                             +.055*min(3.,hand[p][r]) for r in range(5))
            liquid.append(sum(need[p][r]*(attainable[r]/(.18+attainable[r])) for r in range(5)))
            ports.append(credit)
        return tuple(map(role,(inc,rare,liquid,ports)))
    bytile={}
    base=summary(oldtile)
    base_score=bot.score(v,anchor)
    def theft(victim):
        if victim is None:return (0.,0.)
        h=hand[victim]
        if not sum(h):return (0.,0.)
        weights=tuple(n/sum(h) for n in h)
        drop=priorities(victim,tuple(max(0.,n-1.) for n in h))
        return (sum(w*z for w,z in zip(weights,need[s])),
                sum(w*z for w,z in zip(weights,drop))*(.95 if victim in leaders else .5))
    take0,den0=theft(anchor.args[1])
    involved=[]
    for a in opts:
        t,victim=a.args
        if t not in bytile:bytile[t]=summary(t)
        z=bytile[t]
        dif=tuple(f*(x-y)*j for f,k,l in zip((1.4,2.8,.75,3.),z,base) for x,y,j in zip(k,l,(1,-1,-1)))
        gain,deny=theft(victim)
        oldmarket=base[2][1]+base[2][2];newmarket=z[2][1]+z[2][2]
        gap=max(-2.,min(2.,(bot.score(v,a)-base_score)/4))
        f=(1.,gap,*dif,gain-take0,deny-den0,(oldmarket-newmarket)*.5,
           float(victim!=anchor.args[1]),float(any(ft[t][p][r] for p in leaders for r in range(5))),
           float(t==oldtile),float(v.turn<30), (v.scores[s]-top)/5,top/10,z[2][0]/3,newmarket/6)
        involved.append((a,f))
    return tuple(involved)

def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor","width","mode"}:raise ValueError("Invalid robber-market settings")
    w,f,n,m=(cfg[k] for k in ("weights","floor","width","mode"))
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(y) not in (float,int) or not isfinite(y) or abs(y)>8 for y in w)
       or type(f) not in (float,int) or not isfinite(f) or not 0<=f<=.5 or type(n) is not int or not 3<=n<=12
       or m not in ("all","same-victim","high-impact")):raise ValueError("Invalid robber-market weights")
    return tuple(w),f,n,m

class RobberMarketBot(WinningOfferBot):
    def __init__(self,*args,offer,market):
        super().__init__(*args,offer=offer)
        self.route_weights,self.route_floor,self.width,self.mode=market
        self.last_market=()
        self.market_checks=0

    def choose(self,v):
        self.last_market=()
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if locked or self.last_certificate or self.last_winning_quote or a.kind!="robber" or v.seat!=active_seat(v):
            return a
        opts=options(self,v,a)
        allowed=[(x,f) for x,f in opts if x!=a and (self.mode!="same-victim" or x.args[1]==a.args[1])
                 and (self.mode!="high-impact" or max(abs(z) for z in f[2:14])>=.06)]
        allowed.sort(key=lambda row:row[1][1],reverse=True)
        if not allowed:return a
        self.market_checks+=1
        val,b=max(((sum(w*z for w,z in zip(self.route_weights,f)),x) for x,f in allowed[:self.width]),
                  key=lambda p:p[0])
        if val<=self.route_floor:return a
        self.last_market=(a,b,val)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RobberMarketBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),market=configure(cfg["robber_market"]))
