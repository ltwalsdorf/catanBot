"""Use visible award distances to reweight paid road and development decisions."""
from dataclasses import replace
from planning_winning_offer import WinningOfferBot, policy as original
from planning_v2 import parameters
from simulator import longest_road

MODES=("nearest","reverse","road","army")


def gap(values,own,holder,minimum):
    if holder==own:
        return None
    target=max(minimum,1+max(v for i,v in enumerate(values) if i!=own))
    return max(1,target-values[own])


def direction(view,mode):
    if (view.phase!="main" or view.offer is not None or
        not 5<=view.scores[view.seat]<=8 or max(view.scores)>=9 or
        not any(a.kind in ("road","buy") for a in view.actions)):
        return 0
    own=view.seat
    roads=tuple(longest_road(view.buildings,view.roads,i) for i in range(4))
    road=gap(roads,own,view.road_award,5)
    army=gap(view.knights_played,own,view.army_award,3)
    r=(road if road is not None and road<=2 else 3)
    k=(2*army if army is not None and army<=1 and view.development_remaining else 3)
    sign=(1 if r<k else -1 if k<r else 0)
    if sign==0:
        return 0
    return {"nearest":sign,"reverse":-sign,"road":1,"army":-1}[mode]


def scaled(p,sign):
    return replace(p,road_value=p.road_value*1.20**sign,road_award=p.road_award*1.24**sign,
                   buy_value=p.buy_value*1.18**(-sign),army=p.army*1.18**(-sign))


class AwardRouteBot(WinningOfferBot):
    def choose(self,view):
        if self.cert_queue:
            return super().choose(view)
        s=direction(view,self.route_mode)
        if not s:
            return super().choose(view)
        before=self.policy,self.weights
        self.policy,self.weights=self.route_profiles[s]
        try:
            return super().choose(view)
        finally:
            self.policy,self.weights=before


def policy(seed,seat,cfg):
    bot=original(seed,seat,cfg)
    if "award_route" not in cfg:
        return bot
    mode=cfg["award_route"]
    if mode not in MODES or type(bot) is not WinningOfferBot:
        raise ValueError("Unsupported award-route checkpoint")
    bot.__class__=AwardRouteBot
    bot.route_mode=mode
    pairs={}
    for s in (-1,1):
        p=scaled(bot.policy,s)
        parameters(vars(p))
        pairs[s]=p,replace(bot.weights,expansion=p.road_value,road_race=p.road_award,
                           development=p.buy_value,army_race=p.army)
    bot.route_profiles=pairs
    return bot
