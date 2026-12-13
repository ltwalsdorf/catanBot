"""Improve the requested cards in an already approved counteroffer."""
from itertools import combinations_with_replacement
from math import isfinite
from simulator import Action,COSTS,bank_rate,bundle,covers
from weighted_bot import build_deficit
from resource_tracker import change
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer

ARCH="planning-counter-bundle-v1"
FEATURES=("own_gain","ordinary_candidate_score","predicted_acceptance","rival_threat","posterior_affordability",
          "gained_city","gained_settlement","gained_buy","gained_road","now_funded_point",
          "missing_point","bank_finish","high_vp_risk","offered_cards_kept","original_request_overlap",
          "rival_scarcity","own_scarcity","discounted_port","own_pips_needed","concentrated_request","rival_request_spare")
BUNDLES={n:tuple(bundle(x) for x in combinations_with_replacement(range(5),n)) for n in (1,2,3)}

def features(bot,v,rival,give,take):
    o=v.offer
    hold=change(v.hand,give,take)
    gain=bot.own_value(v,rival,give,take)
    acceptance,risk=bot.rival_terms(v,rival,give,take,known=True)
    posterior=bot.beliefs(rival)
    total=max(1e-12,sum(posterior.values()))
    prob=spare=0.
    for hand,p in posterior.items():
        if covers(hand,take):
            prob+=p
            spare+=p*sum(min(2,h-t) for h,t in zip(hand,take) if t)
    gp=[]
    for k in ("city","settlement","buy","road"):
        c=COSTS[k]
        gp.append((1/(1+build_deficit(hold,c)))-(1/(1+build_deficit(v.hand,c))))
    legal=[COSTS[k] for k in possible_builds(v,v.seat)]
    missing=min((build_deficit(hold,cost) for cost in legal),default=4)
    ports=tuple(bank_rate(v.board.ports,v.buildings,v.seat,k) for k in range(5))
    funded_bank=any(build_deficit(hold,cost)==1 and
                any(x<n and b for x,n,b in zip(hold,cost,v.bank)) and
                any(x-n>=rate for x,n,rate in zip(hold,cost,ports)) for cost in legal)
    econ=production(v.board,v.buildings,v.robber)
    rare=lambda p:sum(max(0.,.35-u)*c for u,c in zip(econ[p],take))
    hand_profit=gain*(.18+acceptance)*bot.deal.counter-bot.deal.risk*risk
    return (gain/6,hand_profit/8,acceptance,risk,prob/total,*gp,float(missing==0),
            missing/4,float(funded_bank),risk*v.scores[rival]/10,
            sum(min(x,y) for x,y in zip(o.give,take))/3,sum(min(x,y) for x,y in zip(o.take,give))/3,
            rare(rival),rare(v.seat),sum(n*(4-r) for n,r in zip(take,ports))/6,
            sum(c/(1+u*5) for c,u in zip(take,econ[v.seat]))/3,max(take)/3,spare/(3*total))

def options(bot,v,a):
    o=v.offer
    if (v.phase!="main" or o is None or o.target!=v.seat or o.maker!=active_seat(v) or
        a.kind!="counter" or Action("counter") not in v.actions or v.scores[v.seat]>=8 or v.scores[o.maker]>=9 or
        bot.last_winning_quote or bot.last_certificate or bot.cert_queue):
        return ()
    rival,give,take=a.args
    if rival!=o.maker or not covers(v.hand,give):return ()
    base=features(bot,v,rival,give,take)
    result=[]
    for req in BUNDLES.get(sum(take),()):
        if req==take or any(x and y for x,y in zip(give,req)) or sum(req)>v.hand_sizes[rival]:continue
        f=features(bot,v,rival,give,req)
        if f[0]<=0 or f[0]<base[0]-.10 or f[3]>base[3]+.025 or f[4]<.055:
            continue
        # Preserve the exact positive net-card premium and pass the same
        # original trade defense logic for this particular substitution.
        _,enough=bot.assess(v,rival,give,req)
        if not enough:continue
        result.append((Action("counter",(rival,give,req)),tuple(x-y for x,y in zip(f,base)),f[4],base[4]))
    return tuple(sorted(result,key=lambda row:-(row[1][1]+.22*row[1][4]))[:6])

def read_bundle(c):
    if not isinstance(c,dict) or set(c)!={"early_weights","win_weights","floor","mix","stage"}:
        raise ValueError("Invalid counter-bundle checkpoint")
    def vector(k):
        w=c[k]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(t) not in (int,float) or not isfinite(t) or abs(t)>25 for t in w):
            raise ValueError("Invalid counter-bundle weights")
        return tuple(w)
    m,f,s=(c[k] for k in ("mix","floor","stage"))
    if any(type(z) not in (int,float) or not isfinite(z) for z in (m,f)) or not 0<=m<=1 or not 0<=f<=.5 or s not in ("all","safe","simple"):
        raise ValueError("Invalid counter-bundle limits")
    return vector("early_weights"),vector("win_weights"),m,f,s

class CounterBundleBot(WinningOfferBot):
    def __init__(self,*args,offer,counter_bundle):
        super().__init__(*args,offer=offer)
        e,w,m,self.bundle_floor,self.bundle_stage=counter_bundle
        self.bundle_weights=tuple(m*x+(1-m)*y for x,y in zip(e,w))
        self.last_bundle_override=()
    def choose(self,v):
        self.last_bundle_override=()
        a=super().choose(v)
        rows=options(self,v,a)
        best=[]
        for b,x,p,q in rows:
            if self.bundle_stage=="safe" and (p<q-.12 or x[0]<-.04):continue
            pred=(.22*x[0]+.17*x[2]+.30*x[4]-.44*x[3]+.19*x[9]) if self.bundle_stage=="simple" else sum(u*z for u,z in zip(self.bundle_weights,x))
            best.append((pred,x[0],b,p,q))
        if not best:return a
        pred,_,b,p,q=max(best,key=lambda t:t[:2])
        if pred<=self.bundle_floor:return a
        self.last_bundle_override=(a,b,pred,p,q)
        return b

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return CounterBundleBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),counter_bundle=read_bundle(cfg["counter_bundle"]))
