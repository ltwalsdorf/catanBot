"""Rerank immediate purchases with learned paired continuation values."""
from math import isfinite

from planning_certified_finish import initial,score,steps
from planning_spend_frontier import apply,positions
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,read_offer,read_commit,
    parameters,read_cards,read_counter,read_monopoly,read_premium,read_snake,read_defense)
from simulator import Action,COSTS,covers,longest_road
from weighted_bot import build_deficit

BUILD=("city","settlement")
SPEND=(*BUILD,"buy","road")
POINT=("city","settlement")
FEATURES=("city","settlement","buy","road","asset_points","yield_gain","ports","next_site",
          "cards","next_city","next_settlement","next_dev","funded_second_point","hand_is_safe",
          "prior","early_production","rival_clock","open_settlement","board_engine","cheap_edge")

def menu(bot,v,a):
    # Narrow scope: no savings/end, bank exchanges, trades or development plays.
    if (a.kind not in SPEND or v.phase!="main" or v.offer is not None or
        active_seat(v)!=v.seat or not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9 or
        not any(x.kind in BUILD and x.kind!=a.kind for x in v.actions)
        and not (a.kind in BUILD and any(x.kind in ("buy","road") for x in v.actions))):
        return ()
    root=(initial(v),0)
    seat=v.seat
    p0,port0,_,site0=positions(v.board,v.buildings,v.roads,seat,v.robber)
    rivals=max(p for i,p in enumerate(v.scores) if i!=seat)
    lengths=tuple(longest_road(v.buildings,v.roads,s) for s in range(4)) if any(z.kind=="road" for z in v.actions) else None
    def row(act):
        state,bought=apply(root,v,act)
        prod,port,goals,site=positions(v.board,state.buildings,state.roads,seat,v.robber)
        goals=dict(goals)
        point=score(state,seat)-v.scores[seat]
        prior=bot.score(v,act,lengths)
        funded=any(z.kind in POINT for z in steps(state,seat,v.board,bank=False))
        fh=state.hand
        readiness=lambda k:1/(1.+build_deficit(fh,COSTS[k]))**2
        values=(*[float(act.kind==k) for k in SPEND],point/2.,prod-p0,port-port0,site-site0,
                min(sum(fh),12)/12.,readiness("city") if "city" in goals else 0.,
                readiness("settlement") if "settlement" in goals else 0.,
                readiness("buy") if v.development_remaining>bought else 0.,
                float(funded),float(sum(fh)<=7),max(-2.,min(10.,prior))/10.,
                (prod-p0)*max(0.,1-v.turn/90.),point*(rivals/9.),float("settlement" in goals),
                (prod-p0)*(1+p0),float(act.kind=="road" and site>site0))
        proxy=.33*prior+2.1*point+2.0*(prod-p0)+.6*site+.52*funded
        return proxy,values
    base,vec=row(a)
    by_kind={}
    for x in v.actions:
        if x.kind not in SPEND or x.kind==a.kind or not ({x.kind,a.kind}&set(BUILD)):continue
        priority,feat=row(x)
        if priority<base-6.:continue
        y=(x,tuple(b-c for b,c in zip(feat,vec)),priority,base)
        if x.kind not in by_kind or (priority,x.args)>(by_kind[x.kind][2],by_kind[x.kind][0].args):
            by_kind[x.kind]=y
    return tuple(sorted(by_kind.values(),key=lambda z:(-z[2],z[0].kind,z[0].args)))


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"early_weights","win_weights","mix","floor","stage"}:
        raise ValueError("Invalid purchase-choice configuration")
    for k in ("early_weights","win_weights"):
        w=raw[k]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>8 for x in w):
            raise ValueError("Invalid purchase-choice weights")
    for k in ("mix","floor"):
        x=raw[k]
        if type(x) not in (int,float) or not isfinite(x) or not 0<=x<=1:raise ValueError("Invalid mix or floor")
    if raw["stage"] not in ("all","point-to-point","proxy"):raise ValueError("Invalid action scope")
    return raw


class PurchaseChoiceBot(WinningOfferBot):
    def __init__(self,*args,offer,purchase):
        super().__init__(*args,offer=offer)
        self.purchase=purchase
        self.last_purchase=()

    def choose(self,v):
        self.last_purchase=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and
                       self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v)
        if protected or self.last_certificate or self.last_winning_quote:return a
        p=self.purchase
        other=menu(self,v,a)
        ranked=[]
        for b,x,prior,base in other:
            if p["stage"]=="point-to-point" and not (a.kind in BUILD and b.kind in BUILD):continue
            early=sum(w*z for w,z in zip(p["early_weights"],x))
            win=sum(w*z for w,z in zip(p["win_weights"],x))
            edge=(prior-base)*.033 if p["stage"]=="proxy" else p["mix"]*early+(1-p["mix"])*win
            ranked.append((edge,prior,b))
        if not ranked:return a
        edge,_,b=max(ranked,key=lambda x:(x[0],x[1],x[2].kind,x[2].args))
        if edge<=p["floor"]:return a
        self.last_purchase=(a,b,edge)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-purchase-choice-v1":return older(seed,seat,cfg)
    return PurchaseChoiceBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),purchase=configure(cfg["purchase_choice"]))
