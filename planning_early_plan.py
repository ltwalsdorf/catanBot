"""Select a bounded opening economy plan from visible post-setup context."""
from math import isfinite
from board import EDGES,TILES,TOUCHES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import read_snake
from planning_trade_defense import DefenseBot,active_seat,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters,production
from resource_tracker import change
from simulator import COSTS,available_road_sites,bank_rate,longest_road
from weighted_bot import build_deficit,position_build_objectives,settlement_site_open

PLANS=("expand","city","develop")
MOVES=("settlement","road","city","buy","end")
FEATURES=("bias","seat","hand","wood","brick","wool","grain","ore",
          "two_road_rate","city_rate","buy_rate","own_rate","relative_rate","open_site",
          "road_gap","settlement_gap","city_gap","buy_gap","port","current_city_quality",
          "opposite_start","direct_expand","prod_imbalance","hand7")
HORIZON=4


def pips(board,v):
    return sum(6-abs(7-board.numbers[t]) for t in TOUCHES[v] if board.numbers[t])


def route(v,action=None):
    s=v.seat
    roads=list(v.roads)
    if action is not None:
        roads[action.args[0]]=s
    roads=tuple(roads)
    # Open reachable spots now, or the best spot one additional road away.
    vertices={p for i,e in enumerate(EDGES) if roads[i]==s for p in e}
    ready=max((pips(v.board,p) for p in vertices if settlement_site_open(v.buildings,p)),default=0)
    next_quality=max((pips(v.board,p) for e in available_road_sites(v.buildings,roads,s) for p in EDGES[e]
                      if p not in vertices and settlement_site_open(v.buildings,p)),default=0)
    return ready,next_quality


def eligible(v):
    return v.phase=="main" and v.offer is None and v.seat==active_seat(v)


def context(v):
    s=v.seat
    rates=production(v.board,v.buildings,v.robber)
    wood,brick,wool,grain,ore=rates[s]
    ready,ahead=route(v)
    deficit=lambda k:build_deficit(v.hand,COSTS[k])/sum(COSTS[k])
    port=max((rates[s][r]/bank_rate(v.board.ports,v.buildings,s,r) for r in range(5)
              if bank_rate(v.board.ports,v.buildings,s,r)<4),default=0)
    cities=max((pips(v.board,i)/12 for i,b in enumerate(v.buildings) if b==(s,1)),default=0)
    return (1.,s/3.,sum(v.hand)/10.,*(min(4,n)/4. for n in v.hand),
            min(wood,brick),min(grain/2,ore/3),min(wool,grain,ore),
            sum(rates[s]),sum(rates[s])-max(sum(rates[i]) for i in range(4) if i!=s),
            max(ready,.6*ahead)/12.,*(deficit(k) for k in ("road","settlement","city","buy")),
            port,cities,float(s==3),float(ready>0),max(rates[s])-min(rates[s]),float(sum(v.hand)>=7))


def apply_plan(bot,v,original,plan,start,turns=HORIZON):
    if plan not in PLANS or not eligible(v) or not start<=v.turn<start+4*turns or original.kind not in MOVES:
        return original
    if v.scores[v.seat]>=8 or max(v.scores)>=8:
        return original
    own=v.seat
    road_lengths=(tuple(longest_road(v.buildings,v.roads,s) for s in range(4))
                  if bot.weights.road_race and any(a.kind=="road" for a in v.actions) else None)
    base=bot.score(v,original,road_lengths)
    if base>=100:
        return original
    prev=route(v) if plan=="expand" else None
    site_exists=any(k=="settlement" for k,_ in position_build_objectives(v.buildings,v.roads,own))
    initial_city=build_deficit(v.hand,COSTS["city"])
    affordable_city=initial_city==0
    best_city=max((pips(v.board,i) for i,b in enumerate(v.buildings) if b==(own,1)),default=0)
    def correction(a):
        k=a.kind
        if plan=="expand":
            if k=="settlement":return .7+.15*pips(v.board,a.args[0])
            if k=="road":
                immediate,next_=route(v,a)
                # A dangling road without a legal new route is not expansion.
                return min(3.7,.6*max(0,immediate-prev[0])+.23*max(0,next_-prev[1]))-.40
            if k=="buy" and (prev[0] or prev[1]) and build_deficit(v.hand,COSTS["settlement"])<=1:
                return -1.45
            if k=="city" and site_exists and any(x.kind=="settlement" for x in v.actions):
                return -1.40
            return 0.
        if plan=="city":
            if k=="city":return .7+.17*pips(v.board,a.args[0])
            if best_city>=8 and k=="buy" and initial_city<=2:
                lost=build_deficit(change(v.hand,COSTS["buy"]),COSTS["city"])-initial_city
                return -.68*lost if sum(v.hand)<=8 else -.22*lost
            if k=="end" and best_city>=9 and initial_city==1 and sum(v.hand)<8:
                return .90
            return 0.
        if k=="buy":
            return .35 if affordable_city and best_city>=8 else 2.55+(.55 if not site_exists else 0.)
        if k=="road":
            return -.7
        return 0.
    value=base+correction(original)
    best=original
    for a in v.actions:
        if a.kind not in MOVES or a==original:
            continue
        score=bot.score(v,a,road_lengths)
        if score<base-4.5:
            continue
        adjusted=score+correction(a)
        if adjusted>value+.01:
            value,best=adjusted,a
    return best


def read_plan(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor","turns"}:
        raise ValueError("Invalid early plan")
    weights,floor,turns=cfg["weights"],cfg["floor"],cfg["turns"]
    if (not isinstance(weights,dict) or set(weights)!=set(PLANS) or any(not isinstance(w,list) or
        len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>10 for x in w)
        for w in weights.values())):
        raise ValueError("Invalid early plan coefficients")
    if type(floor) not in (int,float) or not isfinite(floor) or not 0<=floor<=1 or type(turns) is not int or not 2<=turns<=5:
        raise ValueError("Invalid early plan threshold or length")
    return {p:tuple(weights[p]) for p in PLANS},floor,turns


class EarlyPlanBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,plan):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.early_weights,self.early_floor,self.early_turns=plan
        self.early_start=None
        self.early_plan=None

    def choose(self,v):
        if self.early_start is None and eligible(v) and v.turn<4:
            self.early_start=v.turn
            x=context(v)
            gain,best=max((sum(t*w for t,w in zip(x,self.early_weights[plan])),plan) for plan in PLANS)
            if gain>self.early_floor:self.early_plan=best
        base=super().choose(v)
        return apply_plan(self,v,base,self.early_plan,self.early_start,self.early_turns)


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-early-plan-v1":
        return older(seed,seat,cfg)
    return EarlyPlanBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                        read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                        read_defense(cfg["trade_defense"]),read_plan(cfg["early_plan"]))
