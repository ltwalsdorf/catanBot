"""Switch economic priorities using realized production and construction feedback."""
from dataclasses import replace
from math import exp,isfinite
from planning_economy_router import adjusted
from planning_counteroffer import possible_builds
from planning_road_frontier import reachable
from planning_trade_defense import active_seat
from planning_v2 import production
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS
from weighted_bot import build_deficit

ARCH="planning-economic-feedback-v1"
KEYS=("strength","response","stickiness","min_gap","trade_feedback","signal")
FEATURES=("relative_realized_production","relative_expected_production","build_stall",
          "road_city_supply","open_expansion","current_legal_project","rival_score_gap")
ROLES=("expand","city","deck","recover","base")
# Coherent policy regimes. One arm affects points, funds and quote discipline
# together, rather than adding disconnected bonuses to specific candidates.
PATCHES={
    "base":({},{}),
    "expand":({"road_value":.38,"road_reserve":-.23,"diversity":.26,"road_award":.25,
               "buy_value":-.28,"trade":.08},{"minimum":-.09,"protection":.12,"opening":.20}),
    "city":({"production":.24,"city_resources":.45,"road_reserve":.42,"road_value":-.20,
             "buy_value":-.18,"trade":.10},{"scarcity":.18,"opening":.08,"minimum":-.08}),
    "deck":({"buy_value":.48,"army":.31,"road_value":-.31,"trade":.10},
            {"protection":.20,"opening":-.13,"minimum":.13}),
    "recover":({"diversity":.28,"trade":.37,"road_value":.12,"road_reserve":-.18,
                "robber":.14,"buy_value":-.13},{"minimum":-.23,"opening":.25,"scarcity":.21}),
}

def configure(d):
    if not isinstance(d,dict) or set(d)!=set(KEYS):raise ValueError("Invalid economy feedback fields")
    s,b,j,g,t,m=(d[k] for k in KEYS)
    if (any(type(x) not in (int,float) or not isfinite(x) for x in (s,b,g))
        or not 0<=s<=1.8 or not 0<=b<=1.8 or not 0<=g<=.75 or type(j) is not int or j not in (1,2,3)
        or type(t) is not bool or m not in ("both","income","no_feedback")):
        raise ValueError("Invalid economy feedback settings")
    return s,b,j,g,t,m

def signals(v,history,last_build):
    p=v.seat
    rates=production(v.board,v.buildings,None)
    own=rates[p]
    b_mark=bool(history)
    totals=[sum(z[s] for z in history) for s in range(4)]
    predicted=sum(own)
    rival_total=sum(sum(rates[s]) for s in range(4) if s!=p)/3.
    realized=(totals[p]-(sum(totals)-totals[p])/3.)/(max(1,len(history))*4)
    stall=min(1.,max(0,v.turn-last_build-4)/20)
    front=reachable(v.buildings,v.roads,p,1)
    city_ready=any(k=="city" for k in possible_builds(v,p))
    road=min(own[0],own[1]);city=min(own[3]/2,own[4]/3);deck=min(own[2:5])
    open_now=any(d==0 for _,d in front)
    physical=1. if open_now else .50 if front else 0.
    gap={k:build_deficit(v.hand,COSTS[k]) for k in ("city","settlement","buy")}
    ratio=0. if not rival_total else predicted/rival_total
    return float(b_mark),realized,stall,road,city,deck,physical,city_ready,gap,ratio

def choose_role(v,history,last_build,current,params):
    strength,weight,stick,minimum,trade,signal=params
    if not strength:return "base"
    known,relative,stall,road,city,deck,access,city_ready,gap,ratio=signals(v,history,last_build)
    if signal=="no_feedback":
        relative=stall=0.
    elif signal=="income":
        stall=0.
    r=max(0.,min(1.,1-ratio))
    losing=max(0.,max(v.scores)-v.scores[v.seat]-1)
    drought=min(.75,max(-.5,-relative))*bool(known)
    score={
        "base":minimum,
        "expand":1.18*road+.26*access+.08/(1+gap["settlement"])-.42
                 -weight*.19*stall if access else -.65,
        "city":2.2*city+.23/(1+gap["city"])-.35
               -weight*.10*stall if city_ready else -.65,
        "deck":1.20*deck+.18*(1-access)+.15/(1+gap["buy"])-.38
               if v.development_remaining else -.72,
        "recover":.38*r-.32+weight*(.34*drought+.28*stall+.046*losing),
    }
    # Retain a prior regime unless a rival plan has a real lead.
    if current!="base":score[current]+=.045*stick
    return max(ROLES,key=lambda k:(score[k],k=="base"))

class EconomicFeedbackBot(WinningOfferBot):
    def __init__(self,seed,seat,*args,offer,feedback):
        super().__init__(seed,seat,*args,offer=offer)
        self.feedback=feedback
        self.feedback_seat=seat
        self.window=[]
        self.income=[0]*4
        self.last_build=0
        self.seen_turn=0
        self.last_role_turn=-20
        self.role="base"
        self.slots={}
        self.shadow_off=False
        self.shadow_calls=0
        self.changed_values=0
        self.switches=0
        self.chosen_roles={k:0 for k in ROLES}
        strength,_,_,_,trade,_=feedback
        for k,(weights,terms) in PATCHES.items():
            q=replace(self.policy,**{f:min(8.,getattr(self.policy,f)*exp(a*strength))
                                     for f,a in weights.items()})
            u=replace(self.premium,**{f:min(5.,getattr(self.premium,f)*exp(a*strength))
                                      for f,a in terms.items()}) if trade else self.premium
            self.slots[k]=(q,adjusted(self.weights,q),u)

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="turn":
                self.seen_turn+=1
                if e.data[0]==self.feedback_seat:
                    self.window=(*self.window[-2:],tuple(self.income))
                    self.income=[0]*4
            elif e.kind=="gain":
                seat,cards=e.data
                self.income[seat]+=sum(cards)
            elif e.kind=="build" and e.data[0]==self.feedback_seat and e.data[1] in ("city","settlement"):
                self.last_build=self.seen_turn

    def choose(self,v):
        if (self.shadow_off or v.phase!="main" or active_seat(v)!=v.seat or v.offer is not None
            or v.turn<8 or v.scores[v.seat]>=8 or max(v.scores)>=9 or self.cert_queue):
            return super().choose(v)
        self.shadow_calls+=1
        if v.turn>=self.last_role_turn+4*self.feedback[2]:
            new=choose_role(v,self.window,self.last_build,self.role,self.feedback)
            self.switches+=new!=self.role
            self.role=new
            self.last_role_turn=v.turn
        self.chosen_roles[self.role]+=1
        if self.role=="base":return super().choose(v)
        self.changed_values+=1
        previous=self.policy,self.weights,self.premium
        self.policy,self.weights,self.premium=self.slots[self.role]
        try:
            return super().choose(v)
        finally:
            self.policy,self.weights,self.premium=previous

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return EconomicFeedbackBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),feedback=configure(cfg["economic_feedback"]))
