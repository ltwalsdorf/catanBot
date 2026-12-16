"""Outcome-trained value correction for the in-game robber decision."""
from math import isfinite

from board import TILES
from planning_v2 import LearnedPlanningBot, parameters, production


FEATURES=("tile_total","tile_leaders","tile_self","tile_collateral","resource_pressure",
          "victim_points","victim_hand","steal_utility","victim_development","big_lead_tile",
          "late_tile_denial","shared_tile","victim_resource_need")


def features(bot,view,action):
    tile,victim=action.args
    own=view.seat
    pips=(6-abs(7-view.board.numbers[tile]))/5 if view.board.numbers[tile] else 0
    count=[0]*4
    for v in TILES[tile]:
        if (b:=view.buildings[v]):
            count[b[0]]+=b[1]
    rivals=[i for i in range(4) if i!=own]
    leader=max(view.scores[i] for i in rivals)
    good=sum(count[i] for i in rivals)
    leading=sum(count[i]*(view.scores[i]/10)**2 for i in rivals)
    weighted_resource=0
    r=view.board.resources[tile]
    if r is not None:
        prod=production(view.board,view.buildings,view.robber)
        weighted_resource=pips*sum(count[i]*(.25/(.15+prod[i][r]))*(view.scores[i]/10) for i in rivals)
    vp=hand=steal=dev=need=0
    if victim is not None:
        vp=view.scores[victim]/10
        hand=min(10,view.hand_sizes[victim])/10
        dev=min(5,view.development_sizes[victim])/5
        if bot.tracker and view.hand_sizes[victim]:
            steal=bot.steal_value(view,victim)
            need=sum(n*(h==0) for n,h in zip(bot.tracker.expected_counts(victim),view.hand))/view.hand_sizes[victim]
    return (pips*good,pips*leading,pips*count[own],pips*(good-max(count[i] for i in rivals)),
            weighted_resource,vp,hand,steal,dev,pips*sum(count[i] for i in rivals if view.scores[i]==leader),
            pips*leading*(leader>=8),pips*(sum(c>0 for c in count)>=2),need)


def read_correction(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","scale"}:
        raise ValueError("Invalid robber reranker fields")
    w,s=cfg["weights"],cfg["scale"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(v) not in (int,float) or not isfinite(v) or abs(v)>5 for v in w):
        raise ValueError("Invalid robber reranker coefficients")
    if type(s) not in (int,float) or not isfinite(s) or not 0<=s<=100:
        raise ValueError("Invalid robber correction scale")
    return tuple(w),s


class RobberPlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,correction):
        super().__init__(seed,seat,base)
        self.correct,self.scale=correction

    def score(self,view,action,road_lengths=None):
        value=super().score(view,action,road_lengths)
        if action.kind!="robber" or not self.scale:
            return value
        adjust=self.scale*sum(w*x for w,x in zip(self.correct,features(self,view,action)))
        return value+max(-5,min(5,adjust))


def policy(seed,seat,config):
    arch=config.get("architecture")
    base=parameters(config["parameters"])
    if arch=="planning-robber-v1":
        return RobberPlanningBot(seed,seat,base,read_correction(config["robber"]))
    if arch=="planning-v2":
        return LearnedPlanningBot(seed,seat,base)
    raise ValueError("Unsupported planning architecture")
