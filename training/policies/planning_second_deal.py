"""Make at most one targeted follow-up quote after a real completed own-turn trade."""
from math import isfinite
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat,payer_bundles
from planning_winning_offer import (WinningOfferBot,policy as older,search,BUNDLES,parameters,
    read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import Action,COSTS,covers
from weighted_bot import build_deficit
from resource_tracker import change

ARCH="planning-second-deal-v1"
KEYS=("close","minimum","max_pay","buy","finish_only","monitor")
FEATURES=("prior_trade_confirmed","expected_close","own_point_build","fresh_deck_purchase",
          "certified_post_trade_win","rival_gain","net_cards")

def configure(d):
    if not isinstance(d,dict) or set(d)!=set(KEYS):raise ValueError("Invalid second deal fields")
    c,m,p,b,f,o=(d[k] for k in KEYS)
    if (type(c) not in (float,int) or not isfinite(c) or not .03<=c<=.65
        or type(m) not in (float,int) or not isfinite(m) or not 0<=m<=.9
        or type(p) is not int or p not in (1,2) or any(type(x) is not bool for x in (b,f,o))):
        raise ValueError("Invalid second deal profile")
    return c,m,p,b,f,o

def admissible(a,first):
    p,g,t=a.args
    # No reversal, repeat, or partial reversal with the old counterpart.
    old,paid,got=first
    return p!=old or not any(x and y for x,y in zip(g,got))

def concrete(bot,v,cfg,first):
    close,min_value,max_pay,allow_buy,finish_only,_=cfg
    s=v.seat
    goals=possible_builds(v,s)
    # An ordinary funded point build should have been chosen before asking
    # for a second deal. Never exchange away a funded city or settlement.
    if any(covers(v.hand,COSTS[k]) for k in goals):return ()
    if allow_buy and v.development_remaining and v.scores[s]<=6:goals=(*goals,"buy")
    if not goals or finish_only:return ()
    terms=[]
    outgoing=[g for n in range(1,max_pay+1) for g in BUNDLES[n] if covers(v.hand,g)]
    for take in BUNDLES[1]+BUNDLES[2]+BUNDLES[3]:
        possible=[k for k in goals if not covers(v.hand,COSTS[k]) and
                  sum(min(n,max(0,c-h)) for n,c,h in zip(take,COSTS[k],v.hand))>=1]
        if not possible:continue
        for give in outgoing:
            if sum(give)>sum(take) or any(g and t for g,t in zip(give,take)):continue
            after=change(v.hand,give,take)
            ready=tuple(k for k in possible if covers(after,COSTS[k]))
            if ready:terms.append((give,take,after,ready))
    if not terms:return ()
    result=[]
    own=bot.build_progress(v,v.hand)
    for p,size in enumerate(v.hand_sizes):
        if p==s or not size or v.scores[p]>=8:continue
        records=bot.beliefs(p)
        total=sum(records.values())
        if not total:continue
        rights=possible_builds(v,p)
        targets=rights+(("buy",) if v.development_remaining else ())
        top=sorted(records.items(),key=lambda x:-x[1])[:24]
        def gap(hand):
            return min((build_deficit(hand,COSTS[k]) for k in targets),default=6)
        states=[(h,w/total,gap(h)) for h,w in top]
        for give,take,after,ready in terms:
            if size<sum(take):continue
            a=Action("offer",(p,give,take))
            if not admissible(a,first):continue
            chance=rival=0.
            net=sum(take)-sum(give)
            for hand,w,g0 in states:
                if not covers(hand,take):continue
                new=change(hand,take,give)
                diff=g0-gap(new)
                power=any(not covers(hand,COSTS[k]) and covers(new,COSTS[k]) for k in rights)
                chance+=w*min(.82,max(.015,.23+.22*diff-.14*net+.11*power))
                rival+=w*power
            if chance<close or (v.scores[p]>=7 and rival>.05):continue
            point=any(x!="buy" for x in ready)
            self_gain=bot.build_progress(v,after)-own
            val=chance*(.48+(.32 if point else 0.)+max(0.,self_gain)+.12*net)-rival*(.12+.06*v.scores[p])
            if val>min_value:result.append((val,a,ready,chance,rival))
    if not result:return ()
    value,a,ready,chance,rival=max(result,key=lambda t:(t[0],t[1].args))
    return a,ready,chance,rival,value

class SecondDealBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,second_deal):
        super().__init__(seed,seat,*args,offer=offer)
        self.second_deal=second_deal
        self.seat_for_deal=seat
        self.on_own_turn=False
        self.deals=[]
        self.checked=False
        self.attempted=False
        self.last_second_deal=()
        self.second_offer=None
        self.opportunities=[]
        self.nominated=0
        self.closed=0
        self.rejected=0
        self.countered=0
        self.second_end_checks=0
        self.shadow_off=False

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="turn":
                self.on_own_turn=e.data[0]==self.seat_for_deal
                self.deals.clear()
                self.checked=self.attempted=False
                self.second_offer=None
            elif self.on_own_turn and e.kind=="trade":
                o=e.data[0]
                if self.seat_for_deal in (o.maker,o.target):
                    if self.second_offer and self.attempted:
                        self.closed+=1
                        self.second_offer=None
                    self.deals.append(payer_bundles(o,self.seat_for_deal))
            elif self.second_offer is not None and e.kind in ("reject","cancel","counter"):
                if e.kind=="counter":
                    self.countered+=1
                else:
                    self.rejected+=1
                    self.second_offer=None

    def choose(self,v):
        self.last_second_deal=()
        a=super().choose(v)
        if (self.shadow_off or self.checked or self.attempted or not self.on_own_turn or
            len(self.deals)!=1 or self.last_offer!=v.turn or v.phase!="main" or v.offer is not None or
            active_seat(v)!=v.seat or a.kind!="end" or self.last_certificate or self.last_winning_quote or
            Action("offer") not in v.actions or max(v.scores)>=10):
            return a
        self.checked=True
        self.second_end_checks+=1
        close,minimum,max_pay,buy,finish_only,monitor=self.second_deal
        first=self.deals[0]
        if v.scores[v.seat]>=8:
            exact=search(self,v,max_pay,close,self.dev_played or not self.dev_history_seen,limit=16)
            if exact and admissible(exact[0],first):
                row=(exact[0],"finish",exact[1],exact[2])
            else:row=()
        else:row=()
        if not row and max(v.scores)<9:
            q=concrete(self,v,self.second_deal,first)
            if q:row=(q[0],"build",q[1],q[2])
        if not row:return a
        self.nominated+=1
        self.opportunities.append((v.turn,row[1],row[3],sum(row[0].args[1]),sum(row[0].args[2])))
        if monitor:return a
        self.attempted=True
        self.second_offer=row[0]
        self.last_second_deal=row
        assert not self.cert_queue
        return row[0]

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return SecondDealBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),second_deal=configure(cfg["second_deal"]))
