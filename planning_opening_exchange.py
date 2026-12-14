"""Draft the second settlement with an option for sustainable bilateral exchanges."""
from math import isfinite

from planning_opening_denial import project_draft
from planning_snake import board_features,pair_value
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-opening-exchange-v1"
MIX=(.18,.18,.19,.22,.23)


def inventory(profiles,pair):
    totals=tuple(sum(profiles[v][0][i] for v in pair) for i in range(5))
    # Fixed reference recipe mix, independent of opponent type. Scale demand
    # with overall production to compare a portfolio's composition.
    volume=sum(totals)
    ports={port for v in pair for port in profiles[v][2]}
    out=tuple(max(0.,x-volume*m)*(0.38 if i in ports else .70 if None in ports else 1.)
              for i,(x,m) in enumerate(zip(totals,MIX)))
    need=tuple(max(0.,volume*m-x) for x,m in zip(totals,MIX))
    return out,need


def opportunity(own,others,mode):
    surplus,need=own

    def potential(other):
        give,take=other
        # Keep aggregate resource quantities conserved while estimating the
        # prospective two-way volume; these are pip rates, not inventory cards.
        outgoing=sum(min(r,s) for r,s in zip(surplus,take))
        incoming=sum(min(r,s) for r,s in zip(need,give))
        return outgoing,incoming

    rows=tuple(map(potential,others))
    if not rows:return 0.
    if mode=="pooled":
        # Matched upper proxy allows payment and payment-in-kind across different partners.
        return min(max(o for o,i in rows),max(i for o,i in rows))
    def match(gain,spent):
        return min(gain,spent)
    return max(match(i,o) for o,i in rows)


def evaluate(v,a,profiles,snake,mode):
    values=[]
    for style in (0,1,2):
        result=project_draft(v.board,v.buildings,v.seat,a.args[0],style,snake)
        if result is None:continue
        pairs,_,_,_=result
        hands=[inventory(profiles,p) for p in pairs]
        values.append(opportunity(hands[v.seat],[x for s,x in enumerate(hands) if s!=v.seat],mode))
    return (.75*sum(values)/len(values)+.25*min(values)) if values else 0.


def menu(bot,v,a,mode):
    if v.phase!="setup_settlement" or a.kind!="settlement" or not bot.lookahead.forecast:
        return ()
    own=[i for i,x in enumerate(v.buildings) if x and x[0]==v.seat]
    if len(own)!=1:return ()
    profiles=board_features(v.board)
    p=bot.lookahead
    def base(move):
        return bot.score(v,move)+p.forecast*pair_value(profiles,own[0],move.args[0],p)
    anchor=base(a)
    alts=tuple((b,s) for b,s in sorted(((b,base(b)) for b in v.actions if b.kind=="settlement" and b!=a),
                   key=lambda z:(-z[1],z[0].args))[:6] if s>=anchor-2.25)
    if not alts:return ()
    v0=evaluate(v,a,profiles,p,mode)
    return tuple((b,s-anchor,evaluate(v,b,profiles,p,mode)-v0) for b,s in alts)


def configure(c):
    if not isinstance(c,dict) or set(c)!={"mode","weight"}:
        raise ValueError("Invalid opening exchange fields")
    mode,w=c["mode"],c["weight"]
    if mode not in ("paired","pooled") or type(w) not in (int,float) or not isfinite(w) or not 0<=w<=2:
        raise ValueError("Invalid opening exchange coefficients")
    return mode,w


class OpeningExchangeBot(WinningOfferBot):
    def __init__(self,*args,offer,opening_exchange):
        super().__init__(*args,offer=offer)
        self.opening_exchange=opening_exchange
        self.exchange_info=None

    def choose(self,v):
        self.exchange_info=None
        a=super().choose(v)
        mode,w=self.opening_exchange
        if not w:return a
        options=menu(self,v,a,mode)
        if not options:return a
        b,gap,delta=max(options,key=lambda z:(z[1]+w*z[2],z[0].args))
        if delta<=0 or gap+w*delta<=.015:b=a
        self.exchange_info=(a,b,gap,delta)
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return OpeningExchangeBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),opening_exchange=configure(c["opening_exchange"]))
