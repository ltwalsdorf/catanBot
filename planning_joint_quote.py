"""Compare a matched rectangle of recipients and premium prices for one quote."""
from math import isfinite
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from simulator import Action, COSTS, covers
from resource_tracker import change
from weighted_bot import build_deficit

ARCH = "planning-joint-quote-v1"
ARMS = ("reference", "recipient", "price", "joint")
FEATURES = ("payable", "rival_improves", "rival_point_ready", "own_goal_value",
            "net_cards_when_payable", "rival_strength", "one_extra", "new_partner",
            "extra_x_partner", "initial_affordability_gap_x_extra", "partner_goal_cost_x_extra",
            "pressure_x_rival_progress", "close_weighted_own_value")


def risk_rows(bot, v, p, give, takes, focus_cost):
    belief = bot.beliefs(p)
    total = sum(belief.values())
    if not total:
        return {}
    goals = [COSTS[k] for k in possible_builds(v, p)]
    if v.development_remaining:
        goals.append(COSTS["buy"])
    point_costs = [COSTS[k] for k in possible_builds(v,p)]
    def potential(h):
        return max((1 / (1 + build_deficit(h,c))**2 for c in goals), default=0.)
    top = [(h, w / total, potential(h),
             any(covers(h, c) for c in point_costs))
           for h, w in sorted(belief.items(), key=lambda x:-x[1])[:36]]
    result = {}
    for take in takes:
        out = 0.0
        appetite = 0.0
        point = 0.0
        for h,w,prior,funded in top:
            if not covers(h,take):
                continue
            after = change(h,take,give)
            out += w
            appetite += w * max(0.,potential(after)-prior)
            if not funded and any(covers(after,c) for c in point_costs):
                point += w
        after_me = change(v.hand,give,take)
        own = 1./(1+build_deficit(after_me,focus_cost))
        net = sum(take)-1
        score = out*(.08*net+.22*own)+.45*appetite-.35*point*(v.scores[p]/9)
        result[take] = (out, appetite, point, own, net, score)
    return result


def rectangle(bot, v, a, before, queued):
    if (queued or bot.last_certificate or bot.last_winning_quote or before==v.turn
            or v.phase!="main" or v.offer is not None or v.seat!=active_seat(v)
            or a.kind!="offer" or v.scores[v.seat]>=8 or Action("offer") not in v.actions):
        return ()
    orig,give,take = a.args
    if orig not in range(4) or orig==v.seat or sum(give)!=1 or not 1<=sum(take)<=2:
        return ()
    if v.scores[orig]>=8 or not covers(v.hand,give):
        return ()
    goals = list(possible_builds(v,v.seat))
    if v.development_remaining:
        goals.append("buy")
    if not goals:
        return ()
    after=change(v.hand,give,take)
    goal=max(goals,key=lambda k:(1.1 if k!="buy" else .76)/(1+build_deficit(after,COSTS[k])))
    cost=COSTS[goal]
    # Keep our fixed objective within two cards, without moving further away.
    if build_deficit(after,cost)>min(2,build_deficit(v.hand,cost)):
        return ()
    variants = [tuple(n+(i==j) for i,n in enumerate(take)) for j,need in enumerate(give) if not need]
    quotes=[take,*variants]
    ref=risk_rows(bot,v,orig,give,quotes,cost)
    if not ref or ref[take][0]<.035:
        return ()
    best = None
    for p in range(4):
        if p in (orig,v.seat) or v.hand_sizes[p]<sum(take)+1 or v.scores[p]>=8:
            continue
        rival=risk_rows(bot,v,p,give,quotes,cost)
        if not rival or rival[take][0]<.035:
            continue
        for premium in variants:
            quartet=(ref[take],rival[take],ref[premium],rival[premium])
            if min(x[0] for x in quartet)<.035:
                continue
            # Keep both price controls plausible and avoid switching to a near-leading payout.
            if any(r[2]>.24 for r in quartet) or rival[premium][2]>ref[take][2]+.16:
                continue
            metric=(.55*rival[premium][5]+.20*rival[take][5]+.25*ref[premium][5],
                    min(x[0] for x in quartet))
            if best is None or metric>best[0]:
                best=metric,p,premium,quartet
    if best is None:
        return ()
    _,p,premium,f=best
    old_afford,new_afford=f[0][0],f[1][0]
    appetite_radius=f[1][1]-f[0][1]
    def vector(j,seat):
        pa,app,point,value,net,_=f[j]
        hi=float(j>=2)
        sw=float(j%2==1)
        power=v.scores[seat]/8
        return (pa,app,point,value,net*pa,power,hi,sw,hi*sw,hi*(new_afford-old_afford),
                hi*appetite_radius,point*power,value*(.3*pa+.7*app))
    acts=(a,Action("offer",(p,give,take)),Action("offer",(orig,give,premium)),
          Action("offer",(p,give,premium)))
    features=tuple(vector(j,m.args[0]) for j,m in enumerate(acts))
    return goal, tuple((m,tuple(y-x for x,y in zip(features[0],z))) for m,z in zip(acts,features))


def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor"}:
        raise ValueError("Invalid joint quote configuration")
    w,f=raw["weights"],raw["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES)
            or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w)
            or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5):
        raise ValueError("Invalid joint quote values")
    return tuple(w),f


class JointQuoteBot(WinningOfferBot):
    def __init__(self,*args,offer,joint):
        super().__init__(*args,offer=offer)
        self.quote_weights,self.quote_floor=joint
        self.last_joint_quote=()

    def choose(self,v):
        self.last_joint_quote=()
        before=self.last_offer
        queued=bool(self.cert_queue)
        a=super().choose(v)
        if not any(self.quote_weights):
            return a
        menu=rectangle(self,v,a,before,queued)
        if not menu:
            return a
        goal,rows=menu
        gains=[sum(w*z for w,z in zip(self.quote_weights,x)) for _,x in rows]
        # Deploy only a jointly justified change; each single-axis arm is a control.
        if gains[3]>max(self.quote_floor,gains[1],gains[2]):
            b=rows[3][0]
            self.last_joint_quote=(a,b,goal)
            return b
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return JointQuoteBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),
        read_commit(cfg["commit_finish"]),offer=read_offer(cfg["winning_offer"]),
        joint=configure(cfg["joint_quote"]))
