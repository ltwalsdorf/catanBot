"""Learn play-or-hold Knight decisions from counterfactual game outcomes."""
from functools import lru_cache
from math import isfinite

from board import TILES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot, policy as earlier, read_monopoly
from planning_snake import read_snake
from planning_v2 import parameters, production
from simulator import Game, SEATS

FEATURES=("bias","before_roll","own","leader","lag","own_blocked","roll_unblock",
          "essential_blocked","unblocked_rival","best_target","army_swing","army_gap",
          "knights_in_hand","first_knight","thin_hand","late_victim","dev_alternatives",
          "robber_is_neutral","armies_move_next")


@lru_cache(maxsize=4096)
def board_occupancy(board,buildings):
    result=[]
    for i,corners in enumerate(TILES):
        levels=[0]*4
        for v in corners:
            if buildings[v]:
                who,n=buildings[v]
                levels[who]+=n
        number=board.numbers[i]
        result.append((tuple(levels),(6-abs(7-number))/5 if number else 0.))
    return tuple(result)


def features(view):
    seat=view.seat
    before=view.phase=="roll"
    own=view.scores[seat]
    leader=max(view.scores[i] for i in SEATS if i!=seat)
    vals=board_occupancy(view.board,view.buildings)
    levels,p=vals[view.robber]
    blocked=levels[seat]*p/3
    r=view.board.resources[view.robber]
    own_rate=production(view.board,view.buildings,view.robber)[seat][r] if r is not None else 0.
    essential=blocked*(1/(1+view.hand[r]))/(1+4*own_rate) if r is not None else 0.
    pressures=tuple((view.scores[i]+1)/10 if i!=seat else -1.4 for i in SEATS)
    ranked=[]
    for i,(ls,pp) in enumerate(vals):
        if i==view.robber:
            continue
        denial=pp*sum(l*w for l,w in zip(ls,pressures))/3
        victim=max((view.scores[j]/10 for j in SEATS
                    if j!=seat and ls[j] and view.hand_sizes[j]),default=0.)
        ranked.append((denial+.22*victim,denial,victim))
    _,best,late=max(ranked)
    count=list(view.knights_played)
    count[seat]+=1
    award=Game.award(count,3,view.army_award)
    hurdle=max(3,1+max(count[i] for i in SEATS if i!=seat))
    held=sum(card=="knight" for card,t in view.development if t<view.turn)
    rivals_blocked=p*sum(levels[i]*pressures[i] for i in SEATS if i!=seat)/3
    other=len({a.kind for a in view.actions if a.kind in ("plenty","roads","monopoly")})
    near_rivals=sum(1 for i in SEATS if i!=seat and view.development_sizes[i]
                     and view.knights_played[i]>=count[seat]-1)/3
    return (1.,float(before),(own-2)/7,(leader-2)/7,(leader-own)/7,blocked,
            blocked*before,essential,rivals_blocked,best,
            float(award==seat and view.army_award!=seat),min(4,max(0,hurdle-count[seat]))/4,
            min(1.,held/3),float(view.knights_played[seat]==0),1-min(1.,sum(view.hand)/8),
            late,other/3,float(p==0),near_rivals)


def read_knight_fit(x):
    if not isinstance(x,dict) or set(x)!={"weights","cut"}:
        raise ValueError("Invalid Knight rollout checkpoint")
    w,c=x["weights"],x["cut"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(y) not in (float,int) or not isfinite(y) or abs(y)>5 for y in w):
        raise ValueError("Invalid Knight rollout weights")
    if type(c) not in (float,int) or not isfinite(c) or not -.30<=c<=.15:
        raise ValueError("Invalid Knight cutoff")
    return tuple(w),c


class KnightRolloutBot(MonopolyBot):
    def __init__(self,seed,seat,base,snake,cards,trade,monopoly,knight):
        super().__init__(seed,seat,base,snake,cards,trade,monopoly)
        self._weights,self._cut=knight

    def score(self,view,action,road_lengths=None):
        base=super().score(view,action,road_lengths)
        if action.kind!="knight" or base>=100 or base<=0:
            return base
        value=sum(a*b for a,b in zip(features(view),self._weights))
        return base if value>=self._cut else -.02


def policy(seed,seat,config):
    if config.get("architecture")!="planning-knight-rollouts-v1":
        return earlier(seed,seat,config)
    return KnightRolloutBot(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
                            read_cards(config["cards"]),read_counter(config["counteroffer"]),
                            read_monopoly(config["monopoly"]),read_knight_fit(config["knight_fit"]))
