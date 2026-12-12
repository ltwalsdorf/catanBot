"""Use fitted direct acceptance to rank legally provable winning offers."""
from dataclasses import replace
from math import exp,isfinite
from planning_winning_offer import (BUNDLES,WinningOfferBot,policy as older,read_offer,
    parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit)
from planning_commit_finish import CommitFinishBot,rebuilt
from planning_extended_finish import certificate
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_deficit

FEATURES=("bias","afford","gift","cost","give_multiple","take_multiple","improve_goal",
          "worsen_goal","goal_unlocked","goal_lost","offeree_vp","maker_vp","offeree_hand",
          "port_alternative","buy_unlocked","spare_payment","later_seat","maker_ahead",
          "value_at_high_points","afford_x_net")


def logits(x):
    return 1/(1+exp(-max(-24.,min(24.,x))))


def menu(bot,v,max_pay=3,min_points=8):
    seat=v.seat
    if (v.phase!="main" or v.offer is not None or active_seat(v)!=seat or
            not min_points<=v.scores[seat]<=9 or Action("offer") not in v.actions):
        return []
    hands={p:bot.beliefs(p) for p in range(4) if p!=seat and v.hand_sizes[p]}
    goals={p:tuple(COSTS[k] for k in possible_builds(v,p) if k in ("city","settlement")) for p in hands}
    own_goals=tuple(COSTS[k] for k in possible_builds(v,seat) if k in ("city","settlement"))
    spectra={p:(sorted(d.items(),key=lambda t:-t[1])[:32],sum(d.values())) for p,d in hands.items()}
    rates={p:tuple(bank_rate(v.board.ports,v.buildings,p,r) for r in range(5)) for p in hands}
    funded=[g for n in range(1,max_pay+1) for g in BUNDLES[n] if covers(v.hand,g)]
    permissions=bool(v.development_remaining)
    maker_public=sum(b[1] for b in v.buildings if b and b[0]==seat)+2*(v.road_award==seat)+2*(v.army_award==seat)
    out=[]
    for give in funded:
        ng=sum(give)
        for take in (b for n in (1,2,3) if n==1 or ng==1 for b in BUNDLES[n]):
            if any(x and y for x,y in zip(give,take)):continue
            h=change(v.hand,give,take)
            if sum(h)<2:continue
            closeness=min((build_deficit(h,c) for c in own_goals),default=2)
            nt=sum(take);delta=ng-nt
            for p,(posterior,total) in spectra.items():
                if not total or nt>v.hand_sizes[p]:continue
                mass=aff=improved=worse=gain=lose=port=buy=spare=0.
                for rh,w in posterior:
                    if not covers(rh,take):continue
                    new=change(rh,take,give)
                    values=[(build_deficit(rh,c),build_deficit(new,c)) for c in goals[p]]
                    imp=max((before-after for before,after in values),default=0)
                    aff+=w
                    improved+=w*max(0,imp)
                    worse+=w*max(0,-imp)
                    gain+=w*any(before and not after for before,after in values)
                    lose+=w*any(not before and after for before,after in values)
                    buy+=w*bool(permissions and covers(new,COSTS["buy"]) and not covers(rh,COSTS["buy"]))
                    spare+=w*sum(min(4,max(0,z-2))*k for z,k in zip(rh,take))/nt
                    port+=w*bool(ng==1 and any(rh[r]>=rates[p][r] and nt>=rates[p][r] for r,k in enumerate(take) if k))
                    mass+=w*min(.95,max(.04,.37+.19*delta+.18*imp-.022*v.scores[seat]))
                if aff<=0:continue
                prior=mass/total
                chance=aff/total
                coords=(1.,chance,ng/3,nt/3,float(ng>1),float(nt>1),improved/(3*aff),
                    worse/(3*aff),gain/aff,lose/aff,v.scores[p]/10,maker_public/10,
                    min(1.,v.hand_sizes[p]/12),port/aff,buy/aff,spare/(4*aff),
                    (p-seat)%4/3,float(maker_public>v.scores[p]),gain/aff*(maker_public>=8),
                    chance*delta/2)
                out.append((Action("offer",(p,give,take)),h,prior,coords,.045*(nt-ng)-.055*closeness))
    return out


def search_model(bot,v,weights,blend,floor,played):
    ranked=[]
    for a,h,prior,x,adjust in menu(bot,v,bot.max_pay):
        chance=(1-blend)*prior+blend*logits(sum(w*z for w,z in zip(weights,x)))
        if chance>=floor:ranked.append((chance+adjust,a.args,a,h,chance))
    checked={}
    seat=v.seat
    for _,_,a,h,chance in sorted(ranked,key=lambda z:z[:2],reverse=True):
        if h not in checked:
            if len(checked)>=24:return ()
            p,give,take=a.args
            n=list(v.hand_sizes);n[seat]=sum(h);n[p]+=sum(give)-sum(take)
            state=rebuilt(replace(v,hand=h,hand_sizes=tuple(n)),played)
            checked[h]=certificate(state,4,True,True,420)
        if checked[h]:return a,checked[h],chance
    return ()


def read_learned(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","blend","floor"}:raise ValueError("Invalid learned quote fields")
    w,b,f=(cfg[k] for k in ("weights","blend","floor"))
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(n) not in (float,int) or not isfinite(n) or abs(n)>30 for n in w):
        raise ValueError("Invalid learned quote weights")
    if type(b) not in (float,int) or type(f) not in (float,int) or not 0<=b<=1 or not .02<=f<=.6:
        raise ValueError("Invalid learned quote limits")
    return tuple(w),b,f


class LearnedQuoteBot(WinningOfferBot):
    def __init__(self,*args,offer,learned_quote):
        super().__init__(*args,offer=offer)
        self.learned_quote=learned_quote

    def choose(self,v):
        before=self.last_offer
        a=CommitFinishBot.choose(self,v)
        self.last_winning_quote=()
        if before==v.turn or a.kind not in ("end","offer") or self.last_certificate:
            return a
        result=search_model(self,v,*self.learned_quote,self.dev_played or not self.dev_history_seen)
        if not result:return a
        self.last_winning_quote=result
        self.last_offer=v.turn
        return result[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-learned-quote-v1":return older(seed,seat,cfg)
    return LearnedQuoteBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),learned_quote=read_learned(cfg["learned_quote"]))
