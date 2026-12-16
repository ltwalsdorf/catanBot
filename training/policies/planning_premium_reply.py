"""Reprice a one-for-one incoming deal only when the buyer can benefit at a premium."""
from itertools import combinations_with_replacement
from math import isfinite

from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)
from resource_tracker import change
from simulator import Action, COSTS, bank_rate, covers
from weighted_bot import build_deficit, position_build_objectives

ARCH = "planning-premium-reply-v1"
ACCEPT = Action("accept")
COUNTER = Action("counter")


def configure(raw):
    keys = ("coverage", "demand", "gain", "reciprocity", "max_cards")
    if not isinstance(raw, dict) or set(raw) != set(keys):
        raise ValueError("Invalid premium reply fields")
    c, d, g, r, n = (raw[k] for k in keys)
    if (any(type(x) not in (int, float) or not isfinite(x) for x in (c,d,g,r))
            or not .1 <= c <= .95 or not .05 <= d <= .95 or not 0 <= g <= 1
            or not -1 <= r <= 2 or type(n) is not int or n not in (2,3)):
        raise ValueError("Invalid premium reply bounds")
    return c, d, g, r, n


def projects(v, seat):
    return tuple((COSTS[k],w,k in ("city","settlement")) for k,w in
                 position_build_objectives(v.buildings,v.roads,seat)
                 if k in ("city","settlement") or k=="buy" and v.development_remaining)


def value(hand, goals):
    return max((w/(1+build_deficit(hand,cost))**2+.40*int(point and covers(hand,cost))
                for cost,w,point in goals),default=0.)


def menu(bot,v,a,protected=False):
    o=v.offer
    if (a!=ACCEPT or protected or bot.last_certificate or bot.last_winning_quote or
        bot.counter_seen or v.phase!="main" or o is None or o.target!=v.seat or
        o.maker!=active_seat(v) or COUNTER not in v.actions or
        sum(o.give)!=1 or sum(o.take)!=1 or not covers(v.hand,o.take) or
        v.turn<8 or max(v.scores)>=9):
        return ()
    p,q=v.seat,o.maker
    give=o.take
    goods=give.index(1)
    original=o.give
    if original[goods] or v.hand_sizes[q]<2:
        return ()
    cov,demand,gain,recip,limit=bot.reply
    my_goals, rival_goals=projects(v,p),projects(v,q)
    if not my_goals or not rival_goals:
        return ()
    mine=value(v.hand,my_goals)
    even=change(v.hand,give,original)
    even_gain=value(even,my_goals)-mine
    # An already funded point gain is safer than a claim about buyer appetite.
    if any(covers(even,COSTS[k]) and not covers(v.hand,COSTS[k])
           for k in possible_builds(v,p)):
        return ()
    hints=sorted(((h,w) for h,w in bot.beliefs(q).items() if w>0 and covers(h,original)),
                 key=lambda hw:-hw[1])
    mass=sum(w for _,w in hints)
    if not mass:
        return ()
    tail=hints[:24]
    posterior=[(h,w/mass,value(h,rival_goals),
                value(change(h,original,give),rival_goals)) for h,w in tail]
    # Pruned mass is counted as non-support, not renormalized away.
    even_rival=sum(w*(ev-before) for _,w,before,ev in posterior)
    if even_rival-even_gain<recip:
        return ()
    pool=tuple(i for i in range(5) if i!=goods and any(h[i]>original[i] for h,_,_,_ in posterior))
    price_limit=min(limit,v.hand_sizes[q],bank_rate(v.board.ports,v.buildings,q,goods)-1)
    options=[]
    for n in range(2,price_limit+1):
        for extra in combinations_with_replacement(pool,n-1):
            take=tuple(c+extra.count(i) for i,c in enumerate(original))
            after=change(v.hand,give,take)
            lift=value(after,my_goals)-mine
            if lift<=0 or lift-even_gain<gain:
                continue
            affordable=positive=surplus=0.
            for h,w,before,_ in posterior:
                if not covers(h,take):
                    continue
                affordable+=w
                rival_lift=value(change(h,take,give),rival_goals)-before
                if rival_lift>.06+.04*(n-2):
                    positive+=w
                    surplus+=w*min(1.,rival_lift)
            if affordable<cov or positive<demand:
                continue
            # Higher prices need enough supported value to offset losing the
            # original deal, rather than winning the tie on sticker price.
            score=positive*(lift+.30*(n-1))+.12*surplus-max(0.,even_gain)
            if score>0:
                options.append((score,Action("counter",(q,give,take)),
                                (affordable,positive,even_gain,lift,even_rival)))
    return tuple(sorted(options,key=lambda x:-x[0]))


class PremiumReplyBot(WinningOfferBot):
    def __init__(self,*args,offer,reply):
        super().__init__(*args,offer=offer)
        self.reply=reply
        self.reply_checks=0
        self.reply_changes=0
        self.last_reply=()

    def choose(self,v):
        self.last_reply=()
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if a!=ACCEPT:
            return a
        self.reply_checks+=1
        options=menu(self,v,a,lock)
        if not options:
            return a
        score,b,forecast=options[0]
        self.reply_changes+=1
        self.last_reply=(a,b,score,forecast)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:
        return older(seed,seat,cfg)
    return PremiumReplyBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),reply=configure(cfg["premium_reply"]))
