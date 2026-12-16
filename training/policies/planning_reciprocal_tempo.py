"""Protect early economic tempo from one-sided trades, even at a nominal profit."""
from functools import lru_cache
from math import isfinite

from planning_liquidity_option import PIPS, pay, production_claims
from planning_trade_defense import active_seat,payer_bundles
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import change
from simulator import Action,COSTS,covers
from weighted_bot import build_deficit,position_build_objectives

ARCH="planning-reciprocal-tempo-v1"
ACCEPT=Action("accept")
CONFIRM=Action("confirm")


def configure(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"floor","rival","retention","lead","scope"}:
        raise ValueError("Invalid reciprocal tempo settings")
    f,r,m,l,s=(cfg[k] for k in ("floor","rival","retention","lead","scope"))
    if (any(type(x) not in (int,float) or not isfinite(x) for x in (f,r,m,l)) or
        not 0<=f<=3 or not .1<=r<=2 or not .15<=m<=.9 or not 0<=l<=1 or
        s not in ("early","all","accept")):
        raise ValueError("Invalid reciprocal tempo bounds")
    return f,r,m,l,s


@lru_cache(maxsize=32768)
def value(hand,goals,rolls):
    """Expected best real point or development project; no private deck access."""
    def options(h):
        ready=0.;grad=0.
        for k,w in goals:
            gap=build_deficit(h,COSTS[k])
            grad=max(grad,w/(1+gap)**2)
            if not gap and k in ("city","settlement"):
                ready=max(ready,1.)
        return grad+.45*ready
    now=options(hand)
    if not rolls:return now
    projected=sum(w*options(tuple(x+y for x,y in zip(hand,delta))) for delta,w in rolls)/36
    return .55*now+.45*projected


@lru_cache(maxsize=8192)
def passive_payout(table,bank):
    return tuple((pay(claim,bank)[0],p) for claim,p in zip(table,PIPS))


def terms(bot,v,a,protected):
    floor,rival_scale,min_weight,lead,scope=bot.reciprocal
    p=v.seat
    if (protected or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or v.offer is None
        or a not in (ACCEPT,CONFIRM) or max(v.scores)>=9 or v.turn<8
        or (scope=="early" and v.turn>55) or (scope=="accept" and a!=ACCEPT)):
        return ()
    q,give,take=payer_bundles(v.offer,p)
    # Never undo a tactical/legal victory or allow a new expensive trade.
    if not covers(v.hand,give) or sum(take)<sum(give):
        return ()
    def projects(s):
        opts=position_build_objectives(v.buildings,v.roads,s)
        return tuple((k,w) for k,w in opts if k=="city" or k=="settlement" and w>=4
                     or k=="buy" and v.development_remaining)
    own=projects(p)
    peer=projects(q)
    if not any(k in ("city","settlement") for k,_ in peer) or not own:
        return ()
    active=active_seat(v)
    def payout(s):
        return passive_payout(production_claims(v.board,v.buildings,v.robber,s),v.bank) if s!=active else ()
    my_draw=payout(p)
    rival_draw=payout(q)
    after=change(v.hand,give,take)
    if any(k in ("city","settlement") and covers(after,COSTS[k]) and not covers(v.hand,COSTS[k])
           for k,_ in own):
        return ()  # keep the immediate, observable improvement
    h=bot.beliefs(q)
    usable=sorted(((x,w) for x,w in h.items() if covers(x,take)),key=lambda row:-row[1])
    total=sum(w for _,w in usable)
    if not total:
        return ()
    top=usable[:14]
    weight=sum(w for _,w in top)
    if weight<min_weight*total:return ()
    mine=value(after,own,my_draw)-value(v.hand,own,my_draw)
    other=sum(w*(value(change(x,take,give),peer,rival_draw)-value(x,peer,rival_draw)) for x,w in top)/weight
    scale=1.+lead*(max(-3,min(3,v.scores[q]-v.scores[p]))/3)
    card_profit=.27*(sum(take)-sum(give))
    # Compare both sides on identical supported rival hands, not across two
    # differently selected samples. Truncated tail produces a conservative
    # shrinkage, not a claim about opponent cards.
    gap=rival_scale*scale*other*weight/total-mine-card_profit
    if gap<=floor:return ()
    b=Action("reject" if a==ACCEPT else "cancel")
    return (b,gap,mine,other,weight/total) if b in v.actions else ()


class ReciprocalTempoBot(WinningOfferBot):
    def __init__(self,*args,offer,reciprocal):
        super().__init__(*args,offer=offer)
        self.reciprocal=reciprocal
        self.last_reciprocal=()
        self.tempo_changes=0
        self.tempo_checks=0
        self.shadow_off=False

    def choose(self,v):
        self.last_reciprocal=()
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if self.shadow_off or a not in (ACCEPT,CONFIRM):
            return a
        self.tempo_checks+=1
        row=terms(self,v,a,lock)
        if not row:return a
        self.tempo_changes+=1
        self.last_reciprocal=(a,*row)
        return row[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return ReciprocalTempoBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),reciprocal=configure(cfg["reciprocal_tempo"]))
