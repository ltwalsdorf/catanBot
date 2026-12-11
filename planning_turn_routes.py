"""Compare short legal same-turn point routes with the inherited move."""
from math import isfinite
from board import EDGES,INCIDENT,TOUCHES,settlement_site_open
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from resource_tracker import change
from simulator import Action,COSTS,available_road_sites,bank_rate,bundle,covers

FEATURES=("bias","settlement","bank","road","triple","terminal_site",
          "new_yield","new_resource","residual_hand","reserved_cards",
          "own_points","rival_points","early_yield","short_baseline",
          "orig_buy","orig_end","orig_bank","same_first","port_discount")
KINDS=("end","bank","buy","road")


def routes(view):
    """Every sequence uses only resources and legal sites visible to the bot."""
    if view.phase!="main" or view.offer is not None or active_seat(view)!=view.seat:
        return []
    hand,seat,bld,roads=view.hand,view.seat,view.buildings,view.roads
    if sum(hand)<5 or any(a.kind in ("city","settlement") for a in view.actions):
        return []
    banks=[a for a in view.actions if a.kind=="bank"]
    first_roads=[a.args[0] for a in view.actions if a.kind=="road"]
    if not banks and not first_roads:
        return []
    allow_set=bld.count((seat,1))<5
    sites=set(v for v in range(len(bld)) if settlement_site_open(bld,v)) if allow_set else set()
    current={v for v in sites if any(roads[e]==seat for e in INCIDENT[v])}
    cities=[v for v,b in enumerate(bld) if b==(seat,1)] if bld.count((seat,2))<4 and sum(hand)>=6 else []
    out=[]
    if sites and first_roads:
        for e in first_roads:
            left=change(hand,give=COSTS["road"])
            if not covers(left,COSTS["settlement"]):
                break
            for v in EDGES[e]:
                if v in sites and v not in current:
                    out.append(((Action("road",(e,)),Action("settlement",(v,))),
                                change(left,give=COSTS["settlement"]),4))
    # Generating all roads is unnecessary unless a conversion both funds their
    # full pair cost and preserves an actual new terminus.
    road_set_cost=tuple(a+b for a,b in zip(COSTS["road"],COSTS["settlement"]))
    all_roads=None
    for a in banks:
        give,take=a.args
        rate=bank_rate(view.board.ports,bld,seat,give)
        h=change(hand,bundle([give]*rate),bundle([take]))
        if current and covers(h,COSTS["settlement"]):
            tail=change(h,give=COSTS["settlement"])
            out.extend(((a,Action("settlement",(v,))),tail,rate) for v in sorted(current))
        if cities and covers(h,COSTS["city"]):
            tail=change(h,give=COSTS["city"])
            out.extend(((a,Action("city",(v,))),tail,rate) for v in cities)
        if sites and covers(h,road_set_cost):
            if all_roads is None:
                all_roads=available_road_sites(bld,roads,seat)
            left=change(h,give=road_set_cost)
            for e in all_roads:
                for v in EDGES[e]:
                    if v in sites and v not in current:
                        out.append(((a,Action("road",(e,)),Action("settlement",(v,))),left,rate))
    return out


def alternatives(bot,view,original):
    if original.kind not in KINDS and (view.scores[view.seat]<9 or original.kind!="offer"):
        return []
    if original.kind=="road" and bot.score(view,original)>=1000:
        return []
    out=routes(view)
    if not out:
        return []
    rates=production(view.board,view.buildings,view.robber)[view.seat]
    prior=bot.score(view,original) if original.kind!="offer" else 0.
    original_score=max(-10.,min(10.,prior))/5
    own=view.scores[view.seat]
    opp=max(p for i,p in enumerate(view.scores) if i!=view.seat)
    result=[]
    for actions,left,rate in out:
        first,last=actions[0],actions[-1]
        v=last.args[0]
        gain=new=0.
        for t in TOUCHES[v]:
            n=view.board.numbers[t]
            if not n:
                continue
            p=(6-abs(7-n))/36*(.4 if t==view.robber else 1)
            gain+=p
            if last.kind=="settlement" and rates[view.board.resources[t]]<.15:
                new+=p
        score=bot.site_value(view,v)/6
        future=bot.build_progress(view,left)/5
        x=(1.,float(last.kind=="settlement"),float(first.kind=="bank"),
           float(first.kind=="road"),float(len(actions)==3),score,gain,new,
           min(1.,sum(left)/12),future,own/9,opp/9,gain*max(0.,1-view.turn/90),
           original_score,float(original.kind=="buy"),float(original.kind=="end"),
           float(original.kind=="bank"),float(first==original),(4-rate)/2)
        proxy=4*gain+new+.25*score+.15*future-.20*(len(actions)-2)+.06*(4-rate)
        result.append((proxy,actions,x))
    # The fitted policy never considers exotic low-production routes unseen at fit.
    return sorted(result,key=lambda q:-q[0])[:10]


def read_route(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid route checkpoint")
    w,f=cfg["weights"],cfg["floor"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid route weights")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2:
        raise ValueError("Invalid route threshold")
    return tuple(w),f


class TurnRouteBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,floor):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.route_weights,self.route_floor=weights,floor
        self.route=None

    def choose(self,view):
        if self.route:
            tick,remaining=self.route
            self.route=None
            if view.turn==tick and view.phase=="main" and view.offer is None and remaining[0] in view.actions:
                if len(remaining)>1:
                    self.route=(tick,remaining[1:])
                return remaining[0]
        last_offer=self.last_offer
        original=super().choose(view)
        if view.phase!="main" or view.offer is not None:
            return original
        if view.scores[view.seat]>=9 and any(a.kind in ("city","settlement") for a in view.actions):
            return original
        if not any(self.route_weights) and view.scores[view.seat]<9:
            return original
        pool=alternatives(self,view,original)
        if not pool:
            return original
        if view.scores[view.seat]>=9:
            _,route,_=max(pool,key=lambda z:(-len(z[1]),z[0]))
        elif original.kind in KINDS:
            _,route,x=max(pool,key=lambda z:sum(w*v for w,v in zip(self.route_weights,z[2])))
            if sum(w*v for w,v in zip(self.route_weights,x))<=self.route_floor:
                return original
        else:
            return original
        self.last_offer=last_offer
        self.route=(view.turn,route[1:])
        return route[0]


def policy(seed,seat,config):
    if config.get("architecture")!="planning-turn-routes-v1":
        return older(seed,seat,config)
    return TurnRouteBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                       read_cards(config["cards"]),read_counter(config["counteroffer"]),
                       read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                       read_defense(config["trade_defense"]),*read_route(config["turn_routes"]))
