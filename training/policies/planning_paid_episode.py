"""Learn which funded alternative to take at a fixed intervention propensity."""
from math import exp
from random import Random
from collections import Counter

from planning_episode_rank import EpisodeRank, RESIDUAL_CAP, choose_index, clip, matrix, statistics
from planning_move_rank_stratified import menu

PRIOR_SWITCH=.20
SPEND=frozenset(("city","settlement","road","buy","bank"))


def alternative_distribution(actions, beta):
    w=[exp(clip(sum(v*b for v,b in zip(x,beta,strict=True)),RESIDUAL_CAP)) for x in actions]
    return tuple(v/sum(w) for v in w)


class PaidEpisodeRank(EpisodeRank):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.alternatives=Counter()

    def select(self,bot,v,anchor,locked):
        if (anchor.kind not in SPEND or v.seat!=self.seat or self.last_turn==v.turn or locked or
            getattr(bot,"last_certificate",()) or getattr(bot,"last_winning_quote",())):
            return anchor
        options=tuple((a,f) for a,f in menu(bot,v,anchor,False) if a.kind in SPEND)
        if len(options)<3:
            return anchor
        self.last_turn=v.turn
        self.eligible+=1
        self.alternatives.update(f"{anchor.kind}→{a.kind}" for a,_ in options[1:])
        rng=Random(((self.seed*4+self.seat)*1024+v.turn) ^ 0x79811EF321)
        if rng.random()>=PRIOR_SWITCH:
            return anchor
        x=matrix(options)[1:]
        p=alternative_distribution(x,self.beta)
        i=choose_index(p,rng.random())
        if self.trace:
            g,d=statistics(x,p,i)
            self.g=[u+v for u,v in zip(self.g,g,strict=True)]
            self.fisher=[u+v for u,v in zip(self.fisher,d,strict=True)]
        act=options[i+1][0]
        self.edits[f"{anchor.kind}→{act.kind}"]+=1
        return act
