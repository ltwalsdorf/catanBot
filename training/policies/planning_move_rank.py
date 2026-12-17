"""Public menu and compact fitted action ranker with incumbent win guards."""
from math import isfinite

from planning_action_value import FEATURES, context, features
from planning_trade_defense import payer_bundles
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action

ARCH="planning-move-rank-v1"
ECON=("city","settlement","buy","road","bank","end")
NAMES=FEATURES+("trade_accept","trade_wait",*("trade_out_"+str(i) for i in range(5)),
                *("trade_in_"+str(i) for i in range(5)),"my_points","rival_points","my_hand")


def menu(bot,v,anchor,trade):
    if v.phase!="main" or max(v.scores)>=9 or v.scores[v.seat]<3:
        return ()
    public=(v.scores[v.seat]/10,max(s for i,s in enumerate(v.scores) if i!=v.seat)/10,sum(v.hand)/12)
    if trade:
        if v.offer is None or anchor.kind not in ("accept","reject") or not all(
                Action(k) in v.actions for k in ("accept","reject")):
            return ()
        _,out,inc=payer_bundles(v.offer,v.seat)
        def inputs(a):
            use=a.kind=="accept"
            return (0.,)*len(FEATURES)+(float(use),float(not use),*(n/3*use for n in (*out,*inc)),*public)
        return tuple((a,inputs(a)) for a in (anchor,Action("reject" if anchor.kind=="accept" else "accept")))
    if v.offer is not None or anchor.kind not in ECON:
        return ()
    anchor_score=bot.score(v,anchor)
    best={}
    for a in v.actions:
        if a.kind not in ECON or a.kind==anchor.kind:
            continue
        s=bot.score(v,a)
        if s>=100:
            return ()
        if s>=anchor_score-5.5 and (a.kind not in best or s>best[a.kind][0]):
            best[a.kind]=(s,a)
    if anchor_score>=100 or len(best)<2:
        return ()
    others=sorted(best.values(),key=lambda q:(-q[0],q[1].kind))[:3]
    ctx=context(v)
    return tuple((a,(*features(bot,v,a,s,ctx),*((0.,)*12),*public))
                 for s,a in ((anchor_score,anchor),*others))


def settings(cfg):
    if (type(cfg)!=dict or set(cfg)!={"coefficients","margin","scope"} or
        cfg["scope"] not in ("economic","all") or type(cfg["coefficients"])!=list or
        len(cfg["coefficients"])!=len(NAMES) or any(type(x) not in (int,float) or
        not isfinite(x) or abs(x)>8 for x in cfg["coefficients"]) or
        type(cfg["margin"]) not in (int,float) or not .03<=cfg["margin"]<=.3):
        raise ValueError("Invalid move rank model")
    return tuple(cfg["coefficients"]),cfg["margin"],cfg["scope"]


class MoveRankBot(WinningOfferBot):
    def __init__(self,*args,offer,rank):
        super().__init__(*args,offer=offer)
        self.rank=rank
        self.rank_changes=0

    def choose(self,v):
        locked=bool(self.cert_queue)
        a=super().choose(v)
        if locked or self.last_certificate or self.last_winning_quote:
            return a
        coeff,margin,scope=self.rank
        trade=v.offer is not None
        if trade and scope!="all":
            return a
        options=menu(self,v,a,trade)
        if not options:
            return a
        def value(q):return sum(k*x for k,x in zip(coeff,q[1]))
        best=max(options,key=value)
        if best[0]!=a and value(best)-value(options[0])>=margin:
            self.rank_changes+=1
            return best[0]
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return MoveRankBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),rank=settings(cfg["move_rank"]))
