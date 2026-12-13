"""Outcome-fitted action/context interactions on the released defense model."""
from math import isfinite
from board import TOUCHES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from resource_tracker import change
from simulator import COSTS,bank_rate,bundle,covers
from weighted_bot import build_objectives,build_deficit

KINDS=("city","settlement","buy","road","bank","end")
LOCAL=("intercept","early","own","leader","engine","diversity","hand",
       "build_probability_proxy","purchase_probability_proxy","opportunity","opportunity_early",
       "liquidity_risk","wealth_early","close_race_quality","hand_pressure","baseline_score")
GLOBAL=("spend","progress","residual","strong_port","unlocks_point","unlocks_two_projects",
        "own_position_gain","rival_position_gain","before_and_after_discard_risk","score_in_pressure")
FEATURES=GLOBAL+tuple(f"{k}:{v}" for k in KINDS for v in LOCAL)


def context(view):
    own=view.seat
    opp=max(s for i,s in enumerate(view.scores) if i!=own)
    p=production(view.board,view.buildings,view.robber)
    at=p[own]
    rival=max(sum(p[i]) for i in range(4) if i!=own)
    goals=tuple(k for k,w in build_objectives(view) if (k!="settlement" or w>=4) and
                (k!="buy" or view.development_remaining))
    return at,rival,view.scores[own]/10,opp/10,max(0.,1-view.turn/110),goals


def score_base(bot,view,action):
    return bot.score(view,action)


def acts(bot,view,anchor):
    if view.phase!="main" or view.offer is not None or view.seat!=active_seat(view) or anchor.kind not in KINDS:
        return []
    if view.scores[view.seat]>=9 and any(a.kind in ("city","settlement") for a in view.actions):
        return []
    s0=score_base(bot,view,anchor)
    if s0>=1000:
        return []
    picked={}
    for a in view.actions:
        if a.kind not in KINDS or a.kind==anchor.kind:
            continue
        score=score_base(bot,view,a)
        if score>=1000:
            return []
        if score<s0-10.:
            continue
        if a.kind not in picked or score>picked[a.kind][0]:
            picked[a.kind]=score,a
    return list(picked.values())


def features(bot,view,action,score,ctx):
    k=action.kind
    at,opponent_engine,own,leader,early,goals=ctx
    hand=view.hand
    h=hand
    port=0.
    if k in COSTS:
        h=change(h,give=COSTS[k])
    elif k=="bank":
        out,take=action.args
        rate=bank_rate(view.board.ports,view.buildings,view.seat,out)
        port=(4-rate)/2
        h=change(h,give=bundle([out]*rate),take=bundle([take]))
    prod=div=site=0.
    if k in ("settlement","city"):
        v=action.args[0]
        for t in TOUCHES[v]:
            n=view.board.numbers[t]
            if not n:
                continue
            p=(6-abs(7-n))/36*(.40 if t==view.robber else 1.)
            prod+=p
            div+=p*max(0.,1.-at[view.board.resources[t]]/.24)
        site=.55*bot.site_value(view,v)/5+.45*prod
    elif k=="road":
        site=bot.expansion_value(view,action.args[0])/5
    old_unlocked=sum(covers(hand,COSTS[g]) for g in goals if g in ("settlement","city"))
    unlocked=sum(covers(h,COSTS[g]) for g in goals if g in ("settlement","city"))
    liquidity=float(sum(h)>7)
    race=max(0.,(leader-.45)*2)
    has_port=.5*(sum(bank_rate(view.board.ports,view.buildings,view.seat,i)<=3 for i in range(5))/5)
    vision=min(1.,sum(at))
    buy_def=min(1.,build_deficit(h,COSTS["buy"])/3)
    progress=(bot.build_progress(view,h)-bot.build_progress(view,hand))/5
    before_risk=float(sum(hand)>7)
    ns=min(1.,sum(hand)/12)
    after=min(1.,sum(h)/12)
    ownout=min(1.2,sum(at)+prod)
    rivalout=min(1.2,opponent_engine)
    left=tuple(g for g in goals if (g!=k or k=="buy"))
    closest=min((build_deficit(h,COSTS[g]) for g in left),default=4)
    can_two=False
    for i,g in enumerate(left):
        for other in left[i+1:]:
            can_two=can_two or covers(h,tuple(x+y for x,y in zip(COSTS[g],COSTS[other])))
    base=max(-14.,min(14.,score))/7
    global_x=((sum(hand)-sum(h))/5,progress,after,port,unlocked-old_unlocked,float(can_two),
              (ownout-vision)*(1. if k!="city" else .95)+.12*div,
              (ownout-rivalout)*race if k in ("settlement","city") else 0.,liquidity-before_risk,base*race)
    local=(1.,early,own,leader,vision,sum(min(.4,v) for v in at)/2.,ns,
           1-min(1.,closest/4),1-buy_def,site,site*early,liquidity,ns*early,
           site*race,ns*race,base+has_port*.12)
    pos=KINDS.index(k)*len(LOCAL)
    return (*global_x,*((0.,)*pos),*local,*((0.,)*((len(KINDS)-1)*len(LOCAL)-pos)))


def proposals(bot,view,anchor):
    options=acts(bot,view,anchor)
    if not options:
        return []
    ctx=context(view)
    x=features(bot,view,anchor,score_base(bot,view,anchor),ctx)
    return [(a,tuple(v-w for v,w in zip(features(bot,view,a,score,ctx),x)),score)
            for score,a in options]


def read_value(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid action value checkpoint")
    w,f=cfg["weights"],cfg["floor"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w):
        raise ValueError("Invalid action value coefficients")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2:
        raise ValueError("Invalid action value threshold")
    return tuple(w),f


class ActionValueBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,floor):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.action_weights,self.action_floor=weights,floor

    def choose(self,view):
        original=super().choose(view)
        rows=proposals(self,view,original)
        if not rows:
            return original
        def uplift(row):
            return sum(w*x for w,x in zip(self.action_weights,row[1]))
        alt=max(rows,key=uplift)
        return alt[0] if uplift(alt)>self.action_floor else original


def policy(seed,seat,config):
    if config.get("architecture")!="planning-action-value-v1":
        return older(seed,seat,config)
    return ActionValueBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                          read_cards(config["cards"]),read_counter(config["counteroffer"]),
                          read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                          read_defense(config["trade_defense"]),*read_value(config["action_value"]))
