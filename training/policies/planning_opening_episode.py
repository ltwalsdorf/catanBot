"""Learn which opening settlement to take from entire-game wins."""
from random import Random

from board import NEIGHBORS
from planning_episode_rank import EpisodeRank, choose_index, clip, statistics
from planning_paid_episode import alternative_distribution
from planning_snake import board_features, pair_value

PRIOR_SWITCH=.35
BASE=("pips","resource_diversity","road_balance","city_balance","dev_balance",
      "roll_concentration","port_access","port_fit","rival_proximity","incumbent_site_score")
NAMES=tuple(phase+":"+k for phase in ("first","return") for k in BASE)
ZERO=(0.,)*len(NAMES)


def candidate_rows(bot,v,anchor):
    profiles=board_features(v.board)
    first=next((i for i,b in enumerate(v.buildings) if b and b[0]==v.seat),None)
    rivals={i for i,b in enumerate(v.buildings) if b and b[0]!=v.seat}
    ports={node for a,b,_ in v.board.ports for node in (a,b)}
    choices=[]
    for a in v.actions:
        if a.kind!="settlement":
            continue
        i=a.args[0]
        pips,numbers,own_ports=profiles[i]
        full=pips if first is None else tuple(x+y for x,y in zip(pips,profiles[first][0]))
        chance=bot.score(v,a)
        prior=chance
        if first is not None:
            prior+=bot.lookahead.forecast*pair_value(profiles,first,i,bot.lookahead)
        wood,brick,wool,wheat,ore=full
        nearby=set(NEIGHBORS[i])
        ring={j for k in nearby for j in NEIGHBORS[k]}-{i}-nearby
        port=1. if i in ports else .6 if nearby&ports else .25 if ring&ports else 0.
        xs=(sum(pips)/15,sum(x>0 for x in full)/5,min(wood,brick)/8,
            min(wheat/2,ore/3)/5,min(wool,wheat,ore)/8,
            sum(max(0,x-1) for x in numbers)/2,port,
            max((sum(full)/25 if k is None else full[k]/8 for k in own_ports),default=0.),
            len(ring&rivals)/4,clip(chance/16,1.))
        z=(0.,)*len(BASE)
        choices.append((prior,a,xs+z if first is None else z+xs))
    a0=next(row for row in choices if row[1]==anchor)
    others=sorted((row for row in choices if row[1]!=anchor),key=lambda row:(-row[0],row[1].args))[:3]
    return tuple((a,tuple(clip(x-y,1.) for x,y in zip(xs,a0[2],strict=True))) for _,a,xs in others)


class OpeningEpisodeRank(EpisodeRank):
    def __init__(self,seed,seat,beta,trace,phase):
        self.seed=seed
        self.seat=seat
        self.beta=beta
        self.trace=trace
        self.phase=phase
        self.eligible=0
        self.g=list(ZERO)
        self.fisher=list(ZERO)
        self.edits={}
        self.alternatives={}

    def select(self,bot,v,anchor,locked):
        if (self.eligible or v.seat!=self.seat or v.phase!="setup_settlement" or
            anchor.kind!="settlement" or locked or
            getattr(bot,"last_certificate",()) or getattr(bot,"last_winning_quote",())):
            return anchor
        first=not any(b and b[0]==v.seat for b in v.buildings)
        if first!=(self.phase=="first"):
            return anchor
        options=candidate_rows(bot,v,anchor)
        if len(options)<2:
            return anchor
        self.eligible=1
        self.alternatives[self.phase]=len(options)
        rng=Random((self.seed*4+self.seat) ^ 0x79A16487B3)
        if rng.random()>=PRIOR_SWITCH:
            return anchor
        x=[f for _,f in options]
        p=alternative_distribution(x,self.beta)
        i=choose_index(p,rng.random())
        if self.trace:
            self.g,self.fisher=statistics(x,p,i)
        self.edits[self.phase]=1
        return options[i][0]
