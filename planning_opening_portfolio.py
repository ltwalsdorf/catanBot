"""Select an ordinary planning expert once, from the public opening."""
from dataclasses import replace
from math import isfinite
from board import NEIGHBORS
from planning_snake import board_features
from planning_winning_offer import WinningOfferBot,policy as older,parameters,read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer

ARCH="planning-opening-portfolio-v1"
ARMS=("growth","commerce","routes")
FEATURES=("bias","seat_1","seat_2","seat_3","open_sites","best_total","top_average","city_quality",
          "expansion_quality","balanced_pair","city_pair","expansion_pair","pair_variety","lookahead_space",
          "port_access","port_quality","wood_selection","brick_selection","sheep_selection","wheat_selection",
          "ore_selection","ore_wheat_correlation","road_correlation","pip_concentration","rival_production",
          "rival_city","rival_road","frontier_pressure","premium_city_minus_road")

def vector(v):
    profile=board_features(v.board)
    legal=[a.args[0] for a in v.actions if a.kind=="settlement"]
    if not legal:return (0.,)*len(FEATURES)
    choices=sorted(legal,key=lambda i:(sum(profile[i][0]),i),reverse=True)
    top=choices[:12]
    def score(i):return sum(profile[i][0])
    def city(p):return min(p[3]*1.3,p[4])+.22*p[4]
    def road(p):return min(p[0],p[1])+.12*(p[0]+p[1])
    def corr(i,a,b):
        return sum((6-abs(7-n)) for k,n in enumerate(v.board.numbers) if n and
                   v.board.resources[k] in (a,b) and profile[i][1][n]>=2)
    choices_pair=[]
    for f in choices[:16]:
        for g in choices[:16]:
            if f>=g or f in NEIGHBORS[g]:continue
            p=tuple(a+b for a,b in zip(profile[f][0],profile[g][0]))
            choices_pair.append((p,sum(n>0 for n in p)))
    choose=lambda f,default=0.:max((f(p) for p,_ in choices_pair),default=default)
    own_scores=[profile[i][0] for i in top]
    k=len(top)
    port_quality=max((score(i) for i in legal if profile[i][2]),default=0)
    rival=[profile[i][0] for i,h in enumerate(v.buildings) if h and h[0]!=v.seat]
    pressure=sum(any(v.buildings[q] for q in NEIGHBORS[j]) for i in top for j in NEIGHBORS[i])
    concentrations=sum(max(0,n-1) for i in top for n in profile[i][1])/k
    selection=[max(p[r] for p in own_scores)/10 for r in range(5)]
    return (1.,float(v.seat==1),float(v.seat==2),float(v.seat==3),len(legal)/54,
            score(top[0])/15,sum(map(score,top))/(15*k),
            max(map(city,own_scores))/10,max(map(road,own_scores))/10,
            choose(lambda p:min(city(p),road(p)))/15,choose(city)/18,choose(road)/18,
            max((n for _,n in choices_pair),default=0)/5,min(1.,len(choices_pair)/90),
            sum(bool(profile[i][2]) for i in legal)/18,port_quality/15,*selection,
            sum(corr(i,3,4) for i in top)/(25*k),sum(corr(i,0,1) for i in top)/(25*k),
            concentrations/3,sum(map(sum,rival))/40,max(map(city,rival),default=0)/10,
            max(map(road,rival),default=0)/10,pressure/(3*k),(choose(city)-choose(road))/18)

def apply_expert(bot,p):
    bot.policy=p
    bot.weights=replace(bot.weights,production=p.production,diversity=p.diversity,city_resources=p.city_resources,
             expansion=p.road_value,development=p.buy_value,trading=p.trade,robber_hand=p.robber,
             road_race=p.road_award,army_race=p.army)

def read_portfolio(data):
    if not isinstance(data,dict) or set(data)!={"experts","weights","floor","mode"}:
        raise ValueError("Invalid opening portfolio")
    arms=data["experts"];w=data["weights"];f=data["floor"];m=data["mode"]
    if not isinstance(arms,dict) or set(arms)!=set(ARMS) or not isinstance(w,dict) or set(w)!=set(ARMS):
        raise ValueError("Invalid portfolio experts")
    if type(f) not in (float,int) or not isfinite(f) or not 0<=f<=.25 or m not in ("learned",*ARMS,"base"):
        raise ValueError("Invalid portfolio threshold")
    for arm,x in w.items():
        if not isinstance(x,list) or len(x)!=len(FEATURES) or any(type(z) not in (float,int) or not isfinite(z) or abs(z)>20 for z in x):
            raise ValueError("Invalid fitted portfolio weights")
    return ({a:parameters(arms[a]) for a in ARMS},{a:tuple(w[a]) for a in ARMS},f,m)

class OpeningPortfolioBot(WinningOfferBot):
    def __init__(self,*args,offer,opening_portfolio):
        super().__init__(*args,offer=offer)
        self.experts,self.expert_weights,self.expert_floor,self.expert_mode=opening_portfolio
        self.chosen_expert=None
        self.expert_score=0.
    def choose(self,v):
        if self.chosen_expert is None:
            self.chosen_expert="base"
            if v.phase=="setup_settlement" and not any(b and b[0]==v.seat for b in v.buildings):
                if self.expert_mode in ARMS:
                    self.chosen_expert=self.expert_mode
                elif self.expert_mode=="learned":
                    x=vector(v)
                    score,arm=max((sum(a*b for a,b in zip(self.expert_weights[k],x)),k) for k in ARMS)
                    self.expert_score=score
                    if score>self.expert_floor:self.chosen_expert=arm
                if self.chosen_expert in ARMS:
                    apply_expert(self,self.experts[self.chosen_expert])
        return super().choose(v)

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return OpeningPortfolioBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),opening_portfolio=read_portfolio(cfg["opening_portfolio"]))
