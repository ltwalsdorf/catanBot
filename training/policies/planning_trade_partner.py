"""Choose a recipient without changing the price or the number of trade offers."""
from math import isfinite
from simulator import Action,COSTS,covers
from resource_tracker import change
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_v2 import production
from weighted_bot import build_deficit
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer

ARCH="planning-trade-partner-v1"
FEATURES=("affordability","gain_if_funded","new_point_path","loses_point_path","already_point_path",
          "funded_large_bundle","scarce_relative","own_exchange_value","recipient_points","recipient_leader",
          "dangerous_point_path","production","turn_distance","hand_count","development","scarce_while_leading",
          "wheat_ore_balance","visible_trade_interest","late_point_gift","early_fundable","acceptance_proxy")


def features(bot,v,p,give,take):
    stock=production(v.board,v.buildings,v.robber)
    rngs=stock[p]
    goals=[COSTS[k] for k in possible_builds(v,p)]
    belief=bot.beliefs(p)
    if not belief:return (0.,)*len(FEATURES)
    # Full posterior mass in the denominator. The low-mass tail is not
    # interpreted as evidence the recipient has a convenient hidden hand.
    highest=sorted(belief.items(),key=lambda n:-n[1])[:48]
    normal=max(1e-12,sum(belief.values()))
    payable=improve=created=destroyed=ready=0.
    for h,w in highest:
        if not covers(h,take):continue
        p0=w/normal
        payable+=p0
        after=change(h,take,give)
        if goals:
            old=min(build_deficit(h,c) for c in goals)
            new=min(build_deficit(after,c) for c in goals)
            improve+=p0*(old-new)/4
            created+=p0*(old>0 and new==0)
            destroyed+=p0*(old==0 and new>0)
            ready+=p0*(old==0)
    m=max(1,v.hand_sizes[p])
    scarcity=sum((a-b)*max(0.,.32-r) for a,b,r in zip(give,take,rngs))
    lead=v.scores[p]/10.
    actual_lead=float(v.scores[p]==max(v.scores))
    danger=created*max(0.,(v.scores[p]-4)/5)
    progress=bot.exchange_value(v,p,give,take)
    if not isfinite(progress):progress=-12.
    interest=0.
    for event in v.events:
        if event.kind not in ("offer","counter","trade"):continue
        quote=event.data[0]
        if quote.maker==p:
            interest+=sum(min(a,b) for a,b in zip(quote.take,give))-.5*sum(min(a,b) for a,b in zip(quote.give,give))
    demand=(give[3]+give[4]-take[3]-take[4])*max(0.,.42-rngs[3]-rngs[4])
    proxy=.34*payable+.38*improve+.22*created+.12*scarcity-.10*destroyed
    return (payable,improve,created,destroyed,ready,payable*min(1.,sum(take)/4),
            scarcity,max(-12.,min(12.,progress))/8,lead,actual_lead,danger,sum(rngs)/4,
            ((p-v.seat)%4)/3,min(12,m)/12,min(5,v.development_sizes[p])/5,
            lead*scarcity,demand,max(-3.,min(3.,interest))/3,danger*max(v.scores)/10,
            payable*max(0.,1.-v.turn/96),proxy)


def options(bot,v,a):
    if (v.phase!="main" or v.offer is not None or active_seat(v)!=v.seat or
        a.kind!="offer" or Action("offer") not in v.actions or v.scores[v.seat]>=8 or
        bot.last_winning_quote or bot.last_certificate or bot.cert_queue):
        return ()
    first,give,take=a.args
    if first not in range(4) or first==v.seat or not covers(v.hand,give):
        return ()
    base=features(bot,v,first,give,take)
    result=[]
    for p in range(4):
        if p in (v.seat,first) or v.hand_sizes[p]<sum(take) or v.scores[p]>=9 or v.scores[p]>max(7,v.scores[first]):
            continue
        f=features(bot,v,p,give,take)
        if f[0]<.035 or (f[10]>=.20 and f[10]>base[10]+.08):continue
        result.append((Action("offer",(p,give,take)),tuple(x-y for x,y in zip(f,base)),f[0],base[0]))
    return tuple(sorted(result,key=lambda row:-row[1][-1]))


def read_partner(c):
    if not isinstance(c,dict) or set(c)!={"early_weights","win_weights","floor","mix","stage"}:
        raise ValueError("Invalid partner checkpoint")
    def vector(k):
        w=c[k]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(t) not in (int,float) or not isfinite(t) or abs(t)>25 for t in w):
            raise ValueError("Invalid partner weights")
        return tuple(w)
    m,f,s=(c[k] for k in ("mix","floor","stage"))
    if any(type(z) not in (int,float) or not isfinite(z) for z in (m,f)) or not 0<=m<=1 or not 0<=f<=.5 or s not in ("all","safe","simple"):
        raise ValueError("Invalid partner limits")
    return vector("early_weights"),vector("win_weights"),m,f,s


class TradePartnerBot(WinningOfferBot):
    def __init__(self,*args,offer,trade_partner):
        super().__init__(*args,offer=offer)
        e,w,m,self.partner_floor,self.partner_stage=trade_partner
        self.partner_weights=tuple(m*x+(1-m)*y for x,y in zip(e,w))
        self.last_partner_override=()

    def choose(self,v):
        self.last_partner_override=()
        before=self.last_offer
        a=super().choose(v)
        if before==v.turn:return a
        rows=options(self,v,a)
        if not rows:return a
        scored=[]
        for b,x,p,q in rows:
            if self.partner_stage=="safe" and (p<q-.15 or x[10]>.045):continue
            pred=(x[-1]-.29*x[10]-.07*x[9]) if self.partner_stage=="simple" else sum(u*z for u,z in zip(self.partner_weights,x))
            scored.append((pred,x[-1],b,p,q))
        if not scored:return a
        pred,_,b,p,q=max(scored,key=lambda t:t[:2])
        if pred<=self.partner_floor:return a
        self.last_partner_override=(a,b,pred,p,q)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return TradePartnerBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),trade_partner=read_partner(cfg["trade_partner"]))
