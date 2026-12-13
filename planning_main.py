"""Learn when to buy, build infrastructure, exchange, or save resources."""
from math import isfinite

from planning_v2 import LearnedPlanningBot, parameters, production
from resource_tracker import change
from simulator import COSTS, bank_rate, bundle
from weighted_bot import build_deficit, build_objectives

KINDS=("buy","road","bank","end","city","settlement")
PER_ACTION=("bias","own_vp","rival_pressure","inventory","city_loss","settlement_loss","dev_loss",
            "engine_pace","expansion","site_quality","conversion")


def features(bot,view,action):
    kind=action.kind
    if kind not in KINDS:
        return (0.0,)*(len(KINDS)*len(PER_ACTION))
    own=view.scores[view.seat]
    rival=max(v for i,v in enumerate(view.scores) if i!=view.seat)
    objectives=dict(build_objectives(view))
    hand=view.hand
    result=hand
    if kind in COSTS:
        result=change(hand,give=COSTS[kind])
    elif kind=="bank":
        out,inc=action.args
        cost=bank_rate(view.board.ports,view.buildings,view.seat,out)
        result=change(hand,give=bundle([out]*cost),take=bundle([inc]))
    def loss(k):
        if k not in objectives or (k=="buy" and not view.development_remaining):
            return 0
        return .5*(build_deficit(result,COSTS[k])-build_deficit(hand,COSTS[k]))/(1+build_deficit(hand,COSTS[k]))
    rates=production(view.board,view.buildings,view.robber)[view.seat]
    expansion=bot.expansion_value(view,action.args[0])/4 if kind=="road" else 0
    site=bot.site_value(view,action.args[0])/6 if kind in ("city","settlement") else 0
    conversion=(bot.build_progress(view,result)-bot.build_progress(view,hand))/5
    entries=(1,own/10,max(0,rival-4)/6,min(12,sum(hand))/12,loss("city"),loss("settlement"),
             loss("buy"),min(rates[2:])*3,expansion,site,conversion)
    i=KINDS.index(kind)*len(PER_ACTION)
    return (0.,)*i+entries+(0.,)*(len(KINDS)*len(PER_ACTION)-i-len(entries))


FEATURES=tuple(f"{k}:{f}" for k in KINDS for f in PER_ACTION)


def correction(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","scale"}:
        raise ValueError("Invalid main-turn model format")
    w,s=cfg["weights"],cfg["scale"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(v) not in (int,float) or not isfinite(v) or abs(v)>5 for v in w):
        raise ValueError("Invalid main-turn coefficients")
    if type(s) not in (int,float) or not isfinite(s) or not 0<=s<=80:
        raise ValueError("Invalid main-turn correction strength")
    return tuple(w),s


class MainPlanningBot(LearnedPlanningBot):
    def __init__(self,seed,seat,base,value):
        super().__init__(seed,seat,base)
        self.weights_main,self.scale_main=value

    def score(self,view,action,road_lengths=None):
        score=super().score(view,action,road_lengths)
        if self.scale_main and view.phase=="main" and action.kind in KINDS and score<100:
            scaled=self.scale_main*sum(w*f for w,f in zip(self.weights_main,features(self,view,action)))
            score+=max(-4.5,min(4.5,scaled))
        return score


def policy(seed,seat,config):
    base=parameters(config["parameters"])
    if config.get("architecture")=="planning-main-v1":
        return MainPlanningBot(seed,seat,base,correction(config["main"]))
    if config.get("architecture")=="planning-v2":
        return LearnedPlanningBot(seed,seat,base)
    raise ValueError("Unsupported planning architecture")
