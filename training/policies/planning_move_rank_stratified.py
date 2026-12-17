"""Cross-family move ranker that does not compare raw heuristic scales."""
from math import isfinite

from planning_action_value import features,context
from planning_move_rank import ECON,NAMES,menu as pilot_menu,settings
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-move-rank-stratified-v1"
STRATA=("city","settlement","economic","trade")


def target_available(v,stratum):
    if stratum in ("city","settlement"):
        return v.offer is None and any(a.kind==stratum for a in v.actions)
    if stratum=="economic":
        return v.offer is None and not any(a.kind in ("city","settlement") for a in v.actions)
    return v.offer is not None


def menu(bot,v,anchor,trade):
    if trade:
        return pilot_menu(bot,v,anchor,True)
    if (v.phase!="main" or max(v.scores)>=9 or v.scores[v.seat]<3 or
        v.offer is not None or anchor.kind not in ECON):
        return ()
    base=bot.score(v,anchor)
    if base>=100:
        return ()
    families={}
    for a in v.actions:
        if a.kind not in ECON or a==anchor:
            continue
        s=bot.score(v,a)
        if s>=100:
            return ()
        families.setdefault(a.kind,[]).append((s,a))
    for fs in families.values():
        fs.sort(key=lambda r:(-r[0],r[1].args))
    rows=[(base,anchor)]
    for k in ("city","settlement","buy","bank","road","end"):
        if k!=anchor.kind and k in families:
            rows.append(families[k][0])
    if len(rows)<5 and anchor.kind in ("city","settlement") and anchor.kind in families:
        rows.append(families[anchor.kind][0])
    if len(rows)<2:
        return ()
    ctx=context(v)
    public=(v.scores[v.seat]/10,max(s for i,s in enumerate(v.scores) if i!=v.seat)/10,sum(v.hand)/12)
    return tuple((move,(*features(bot,v,move,s,ctx),*((0.,)*12),*public))
                 for s,move in rows[:5])


class StratifiedMoveRankBot(WinningOfferBot):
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
    return StratifiedMoveRankBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),rank=settings(cfg["move_rank"]))
