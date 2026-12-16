"""Learn which positive-value proactive quotes the intended opponent might accept."""
from math import exp,isfinite
from planning_cards import read_cards
from planning_counteroffer import change_in_finish,possible_builds,read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit,position_build_objectives

FEATURES=("bias","premium","premium_three","rival_liquidity","rival_vp","our_vp","rival_progress",
          "rival_new_point","rival_new_buy","gift_shortage","price_surplus","near_rival",
          "bank_alternative","early_progress","late_premium","surplus_times_progress")


def sigmoid(z):
    return 1/(1+exp(-max(-22.,min(22.,z))))


def quote_data(bot,v,a):
    rival,give,take=a.args
    if rival is None or rival==v.seat or sum(give)!=1 or not 1<=sum(take)<=3 or not covers(v.hand,give):
        return None
    goal_give=give.index(1)
    goals=tuple((k,w) for k,w in position_build_objectives(v.buildings,v.roads,rival)
                if k!="buy" or v.development_remaining)
    points=possible_builds(v,rival)
    funds=bot.beliefs(rival)
    full=sum(funds.values())
    if not full:
        return None
    total=better=immediate=buy=spare=0.
    def progress(h):
        return max((w/(1+build_deficit(h,COSTS[k]))**2 for k,w in goals),default=0.)
    for hand,p in funds.items():
        if not covers(hand,take):
            continue
        h=change(hand,take,give)
        total+=p
        better+=p*(progress(h)-progress(hand))
        immediate+=p*change_in_finish(hand,h,points)
        buy+=p*bool(v.development_remaining and not covers(hand,COSTS["buy"]) and covers(h,COSTS["buy"]))
        spare+=p*sum(max(0,hand[r]-2)*n for r,n in enumerate(take))/sum(take)
    if total/full<.015:
        return None
    price=sum(take)-1
    vp=v.scores[rival]
    rate=bank_rate(v.board.ports,v.buildings,rival,goal_give)
    prod=production(v.board,v.buildings,v.robber)[rival][goal_give]
    prog=better/total
    y=(1.,price/2,float(price==2),min(1.,v.hand_sizes[rival]/12),vp/10,v.scores[v.seat]/10,
       max(-1.,min(1.,prog/3)),immediate/total,buy/total,max(0.,.4-prod),
       min(1.,spare/total/4),float((rival-v.seat)%4==1),(rate-1-price)/4,
       max(0.,1-v.turn/120)*prog/3,price*vp/20,price*float(prog>.4))
    return total/full,y


def candidates(bot,v,base):
    """Keep inherited candidates; only add fair or favorable prices on the same request."""
    out={a:(s,True) for s,a in base}
    for inherited,a in sorted(base,key=lambda x:-x[0])[:3]:
        rival,give,take=a.args
        if rival is None or sum(give)!=1:
            continue
        desired=[r for r,n in enumerate(take) if n]
        if not desired:
            continue
        out_card=give.index(1)
        wanted=max(desired,key=lambda r:bot.own_value(v,rival,give,bundle([r])))
        quote= bundle([wanted])
        replacements=[quote,bundle([wanted,wanted]),bundle([wanted,wanted,wanted])]
        if len(desired)>1:
            other=next(r for r in desired if r!=wanted)
            replacements+= [bundle([wanted,other]),bundle([wanted,other,other])]
        for payment in replacements:
            if (payment[out_card] or sum(payment)>v.hand_sizes[rival] or
                sum(payment)>bank_rate(v.board.ports,v.buildings,rival,out_card)):
                continue
            b=Action("offer",(rival,give,payment))
            if b not in out and bot.own_value(v,rival,give,payment)>0.:
                out[b]=(inherited,False)
    return out


def read_response(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","strength","alternatives"}:
        raise ValueError("Invalid offer response checkpoint")
    w,s,b=cfg["weights"],cfg["strength"],cfg["alternatives"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>25 for x in w):
        raise ValueError("Invalid response coefficients")
    if type(s) not in (int,float) or not isfinite(s) or not 0<=s<=2 or type(b) is not bool:
        raise ValueError("Invalid response settings")
    return tuple(w),s,b


class OfferResponseBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,weights,strength,alternatives):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.quote_weights,self.quote_strength,self.quote_alternatives=weights,strength,alternatives

    def offers(self,v):
        base=list(super().offers(v))
        if not base or not self.quote_strength or v.phase!="main" or v.offer is not None or active_seat(v)!=v.seat:
            yield from base
            return
        all_quotes=candidates(self,v,base) if self.quote_alternatives else {a:(s,True) for s,a in base}
        for a,(prior,inherited) in all_quotes.items():
            coords=quote_data(self,v,a)
            if coords is None:
                if inherited:yield prior,a
                continue
            prob,x=coords
            response=sigmoid(sum(w*z for w,z in zip(self.quote_weights,x)))
            rival,give,take=a.args
            benefit=max(0.,self.own_value(v,rival,give,take))
            exposure=x[7]*(1.3 if v.scores[rival]>=9 else .62 if v.scores[rival]==8 else .18)
            if not inherited and (benefit<=0 or (v.scores[rival]>=8 and x[7]>.20)):
                continue
            value=prob*response*(benefit+.14*(sum(take)-1))-prob*exposure
            blend=min(1.,self.quote_strength)
            if inherited:
                score=(1-blend)*prior+blend*value
            else:
                score=blend*value
            if score>.015:
                yield score,a


def policy(seed,seat,config):
    if config.get("architecture")!="planning-offer-response-v1":
        return older(seed,seat,config)
    return OfferResponseBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                            read_cards(config["cards"]),read_counter(config["counteroffer"]),
                            read_monopoly(config["monopoly"]),read_premium(config["trade_premium"]),
                            read_defense(config["trade_defense"]),*read_response(config["offer_response"]))
