"""A phase-aware, bounded reranker trained on paired game outcomes."""
from math import isfinite

from board import TILES, TOUCHES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot, policy as earlier, read_monopoly, take_count
from planning_snake import read_snake
from planning_v2 import parameters, production
from simulator import COSTS, SEATS, bank_rate, longest_road
from weighted_bot import build_deficit, build_objectives

KINDS=("buy","road","bank","end","city","settlement","roll","knight","monopoly","plenty","roads","robber","skip")
PHASES={"main":5.,"robber":4.,"roll":12.,"free_road":4.}
FEATURES=tuple(f"{k}:{f}" for k in KINDS for f in ("base","vp","urgency","cards","before_roll"))+(
    "net_cards","city_progress","settle_progress","dev_progress","road_progress","oversize","production","target_quality",
    "own_block","rival_block","current_own_block","target_score","target_hand","near_army","development_cards")


def options(bot,view,chosen):
    """Stable, small action menu; do not cross into negotiation or setup."""
    scale=PHASES.get(view.phase)
    if not scale or view.offer or chosen.kind not in KINDS:
        return None,()
    local=tuple(a for a in view.actions if a.kind in KINDS)
    if len(local)<2:
        return None,()
    roads=(tuple(longest_road(view.buildings,view.roads,i) for i in SEATS)
           if bot.weights.road_race and any(a.kind=="road" for a in local) else None)
    base=bot.score(view,chosen,roads)
    if base>=100:
        return base,()
    ranked=[(bot.score(view,a,roads),a) for a in local if a!=chosen]
    ranked.sort(key=lambda x:x[0],reverse=True)
    alt=[(q,a) for q,a in ranked if base-1.6*scale<=q<100]
    if len(alt)>4:
        diverse={}
        for q,a in alt:
            diverse.setdefault(a.kind,(q,a))
        alt=list(dict.fromkeys([*alt[:2],*diverse.values(),*alt]))[:4]
    return base,tuple(alt)


def features(bot,v,a):
    s=v.seat
    own=v.scores[s]/10
    rival=max(x for i,x in enumerate(v.scores) if i!=s)/10
    hand=v.hand
    k=a.kind
    phase=v.phase
    idx=KINDS.index(k)*5
    state=(1.,own,rival,min(15,sum(hand))/15,float(phase=="roll"))
    indicator=(0.,)*idx+state+(0.,)*(len(KINDS)*5-idx-5)
    remaining=list(hand)
    if k in COSTS and phase=="main":
        remaining=[x-y for x,y in zip(hand,COSTS[k])]
    if k=="bank":
        give,take=a.args
        remaining[give]-=bank_rate(v.board.ports,v.buildings,s,give)
        remaining[take]+=1
    elif k=="monopoly":
        r,=a.args
        remaining[r]+=take_count(v,r)
    elif k=="plenty":
        remaining=[x+y for x,y in zip(hand,a.args)]
    remaining=tuple(remaining)
    opts=dict(build_objectives(v))
    def advance(kind):
        if kind not in opts or (kind=="buy" and not v.development_remaining):
            return 0.
        pre=build_deficit(hand,COSTS[kind])
        return (pre-build_deficit(remaining,COSTS[kind]))/(1+pre)
    economy=production(v.board,v.buildings,v.robber)[s]
    site=0.
    my_block=other_block=old_block=target_score=target_hand=0.
    if k in ("city","settlement"):
        site=sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[a.args[0]] if v.board.numbers[t])/15
    elif k=="road":
        site=max(0,bot.expansion_value(v,a.args[0]))/8
    elif k=="robber":
        t,victim=a.args
        odds=(6-abs(7-v.board.numbers[t]))/5 if v.board.numbers[t] else 0.
        previous=(6-abs(7-v.board.numbers[v.robber]))/5 if v.board.numbers[v.robber] else 0.
        my_block=odds*sum(b[1] for i in TILES[t] if (b:=v.buildings[i]) and b[0]==s)/3
        other_block=odds*sum(b[1]*v.scores[b[0]]/9 for i in TILES[t] if (b:=v.buildings[i]) and b[0]!=s)/3
        old_block=previous*sum(b[1] for i in TILES[v.robber] if (b:=v.buildings[i]) and b[0]==s)/3
        if victim is not None:
            target_score=v.scores[victim]/10
            target_hand=min(15,v.hand_sizes[victim])/15
    army=0.
    if k=="knight":
        held=v.knights_played[s]+1
        next_rival=max(v.knights_played[i] for i in SEATS if i!=s)
        army=1/(1+max(0,max(3,next_rival+1)-held))
    return indicator+((sum(remaining)-sum(hand))/5,advance("city"),advance("settlement"),advance("buy"),
                      advance("road"),float(sum(remaining)>7)-(sum(hand)>7),min(1.6,sum(economy)),site,
                      my_block,other_block,old_block,target_score,target_hand,army,min(8,len(v.development))/8)


def read_mix(payload):
    if not isinstance(payload,dict) or set(payload)!={"weights","scale"}:
        raise ValueError("Invalid shared choice checkpoint")
    w,scale=payload["weights"],payload["scale"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(v) not in (float,int) or not isfinite(v) or abs(v)>5 for v in w):
        raise ValueError("Invalid shared choice weights")
    if type(scale) not in (float,int) or not isfinite(scale) or not 0<=scale<=25:
        raise ValueError("Invalid shared choice scale")
    return tuple(w),scale


class ChoiceMixBot(MonopolyBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly,mix):
        super().__init__(seed,seat,base,snake,cards,trade,monopoly)
        self._mix_weights,self._mix_scale=mix

    def choose(self,view):
        chosen=super().choose(view)
        if not self._mix_scale:
            return chosen
        base,alternatives=options(self,view,chosen)
        if not alternatives:
            return chosen
        def value(a):
            return sum(x*w for x,w in zip(features(self,view,a),self._mix_weights))
        anchor=value(chosen)
        best=0.
        result=chosen
        for score,a in alternatives:
            change=(score-base)/PHASES[view.phase]+self._mix_scale*(value(a)-anchor-.018)
            if change>best:
                best,result=change,a
        return result


def policy(seed,seat,config):
    if config.get("architecture")!="planning-choice-mix-v1":
        return earlier(seed,seat,config)
    return ChoiceMixBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                        read_cards(config["cards"]),read_counter(config["counteroffer"]),
                        read_monopoly(config["monopoly"]),read_mix(config["choice_mix"]))
