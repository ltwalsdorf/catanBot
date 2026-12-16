"""Only intervene when a short point route improves on the champion's actual turn."""
from copy import deepcopy
from dataclasses import dataclass, replace

from planning_certified_finish import initial, advance, score, steps
from planning_point_route import (PointRouteBot, base_options, eligible, older, lines,
    FEATURES as OLD_FEATURES, configure as old_configure, parameters, read_snake, read_cards,
    read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from planning_v2 import production
from planning_winning_offer import WinningOfferBot
from simulator import Action, COSTS, Event, ResourceObservation, bank_rate, covers
from weighted_bot import build_deficit

ARCH="planning-route-delta-v1"
KINDS=("city","settlement","buy","road")
KNOWN=("bank","city","settlement","road")
FEATURES=OLD_FEATURES[:13]+OLD_FEATURES[14:]+(
    "forecast_unknown","same_destination","different_point","no_point","net_points",
    "net_road_award","net_production","net_cards","net_city_deficit","net_settlement_deficit",
    "net_buy_deficit","net_road_deficit","net_funded_kinds","net_ports",
    "net_wood","net_brick","net_sheep","net_wheat","net_ore")

@dataclass(frozen=True)
class Shadow:
    state: object
    path: tuple
    stop: str

def funded(v,state):
    build={x.kind for x in steps(state,v.seat,v.board,bank=False)}
    if v.development_remaining and covers(state.hand,COSTS["buy"]):
        build.add("buy")
    return build

def events(v,state,a):
    if a.kind=="bank":
        g,t=a.args
        paid=tuple(bank_rate(v.board.ports,state.buildings,v.seat,r) if r==g else 0 for r in range(5))
        take=tuple(int(r==t) for r in range(5))
        return (Event("bank_trade",(v.seat,paid,take)),)
    return (Event("build",(v.seat,a.kind,a.args[0],COSTS[a.kind])),)

def next_view(v,state,a,nxt):
    e=events(v,state,a)
    # These actions alter only the focal hand; all opponent hand sizes and dev data stay unchanged.
    hands=tuple(sum(nxt.hand) if p==v.seat else size for p,size in enumerate(v.hand_sizes))
    obs=ResourceObservation(v.seat,nxt.hand,hands,nxt.bank,e)
    scores=tuple(score(nxt,v.seat) if p==v.seat else
                 vp+2*(nxt.road_holder==p)-2*(v.road_award==p) for p,vp in enumerate(v.scores))
    return obs, replace(v,hand=nxt.hand,bank=nxt.bank,hand_sizes=hands,buildings=nxt.buildings,
        roads=nxt.roads,road_award=nxt.road_holder,scores=scores,events=e),list(steps(nxt,v.seat,v.board))

def _has_road(state,seat):
    from simulator import available_road_sites
    return bool(available_road_sites(state.buildings,state.roads,seat))

def main_actions(v,state,placements,dev_kinds):
    from itertools import combinations_with_replacement
    from simulator import bundle
    out=[Action("end")]
    for k in dev_kinds:
        if k=="plenty":
            n=min(2,sum(state.bank))
            if n:out.extend(Action(k,bundle(xs)) for xs in combinations_with_replacement(range(5),n)
                            if covers(state.bank,bundle(xs)))
        elif k=="monopoly":out.extend(Action(k,(r,)) for r in range(5))
        elif k!="roads" or _has_road(state,v.seat):out.append(Action(k))
    for k in ("road","settlement","city"):
        out.extend(a for a in placements if a.kind==k)
    if v.development_remaining and covers(state.hand,COSTS["buy"]):out.append(Action("buy"))
    out.extend(a for a in placements if a.kind=="bank")
    if sum(state.hand):out.append(Action("offer"))
    return tuple(out)

def forecast(bot,v,first,limit=7):
    """Use a private policy copy only; halt before random events, trades or dev play."""
    state=initial(v)
    acts=[]
    if first.kind not in KNOWN:
        return Shadow(state,(),first.kind)
    shadow=deepcopy(bot)
    # The current base policy observes every event. When no playable card action is shown,
    # its own observed dev flag distinguishes not-yet-played from already used this turn.
    active_dev=() if bot.dev_played or not bot.dev_history_seen else tuple(sorted({
        k for k,t in v.development if k!="point" and t<v.turn}))
    # Trust engine legality where any card is offered, including in partially restored views.
    if not active_dev:
        active_dev=tuple(sorted({a.kind for a in v.actions if a.kind in ("knight","roads","plenty","monopoly")}))
    a=first
    while len(acts)<limit and a.kind in KNOWN:
        assert a in v.actions
        nxt=advance(state,v.seat,v.board,a)
        obs,v,placements=next_view(v,state,a,nxt)
        state=nxt;acts.append(a)
        if score(state,v.seat)>=10:
            return Shadow(state,tuple(acts),"win")
        v=replace(v,actions=main_actions(v,state,placements,active_dev))
        shadow.observe(obs)
        a=WinningOfferBot.choose(shadow,v)
    return Shadow(state,tuple(acts),a.kind if a.kind not in KNOWN else "limit")

def category(v,route,ref):
    if ref.stop not in ("end","win"):
        return "unknown"
    if route[-1] in ref.path:return "same"
    return "different" if score(ref.state,v.seat)>v.scores[v.seat] else "none"

def delta_options(bot,v,anchor,depth=3,bank=True,road=True, *, include_equal=False):
    opts=base_options(bot,v,anchor,depth,bank,road)
    if not opts:return (),None
    ref=forecast(bot,v,anchor)
    s=v.seat;rs=ref.state
    refprod=sum(production(v.board,rs.buildings,v.robber)[s])
    reffund=funded(v,rs)
    refports=sum(bank_rate(v.board.ports,rs.buildings,s,j) for j in range(5))
    out=[]
    for route,f in opts:
        p=initial(v)
        for a in route:p=advance(p,s,v.board,a)
        cls=category(v,route,ref)
        if not include_equal and cls=="same" and p==rs:continue
        diff=tuple(x-y for x,y in zip(p.hand,rs.hand))
        econ=tuple((build_deficit(rs.hand,COSTS[k])-build_deficit(p.hand,COSTS[k]))/4 for k in KINDS)
        # When unknown, deltas compare to the known prefix, not a claim about the final outcome.
        features=f[:13]+f[14:]+tuple(float(cls==k) for k in ("unknown","same","different","none"))+(
          (score(p,s)-score(rs,s))/3,(int(p.road_holder==s)-int(rs.road_holder==s)),
          sum(production(v.board,p.buildings,v.robber)[s])-refprod,sum(diff)/8,*econ,
          (len(funded(v,p))-len(reffund))/4,
          (refports-sum(bank_rate(v.board.ports,p.buildings,s,j) for j in range(5)))/5,
          *(x/6 for x in diff))
        out.append((route,features,cls,p))
    return tuple(out),ref

def configure(raw):
    from math import isfinite
    w=raw.get("weights",())
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(
       type(x) not in (int,float) or not isfinite(x) or abs(x)>8 for x in w):
        raise ValueError("Invalid route delta weights")
    return (tuple(w),*old_configure({**raw,"weights":[0]*len(OLD_FEATURES)})[1:])

class RouteDeltaBot(PointRouteBot):
    def choose(self,v):
        queued=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions and v.offer is None)
        a=WinningOfferBot.choose(self,v)
        self.last_route=()
        if queued or self.last_certificate or self.last_winning_quote or v.phase!="main" or v.offer is not None:
            self.point_queue=()
            return a
        if self.point_queue and self.point_turn==v.turn and self.point_queue[0] in v.actions:
            x,*q=self.point_queue
            self.point_queue=tuple(q)
            self.last_route=("follow",a,x)
            return x
        self.point_queue=()
        if self.point_turn==v.turn:return a
        paths,ref=delta_options(self,v,a,self.route_depth,self.route_bank,self.route_road)
        if not paths:return a
        self.route_checks+=1
        val,p=max(((sum(w*x for w,x in zip(self.route_weights,f)),p) for p,f,*_ in paths),key=lambda q:q[0])
        if val<=self.route_floor:return a
        self.point_turn=v.turn
        self.point_queue=p[1:]
        self.last_route=("start",a,p,val)
        return p[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return RouteDeltaBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),route=configure(cfg["point_route"]))
