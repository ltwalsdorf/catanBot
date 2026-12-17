"""Small stochastic legal-move actor for outcome-only episodic fitting."""
from collections import Counter
from math import exp
from random import Random

from planning_action_value import FEATURES
from planning_move_rank_stratified import menu

PRIOR_SWITCH=.10
RESIDUAL_CAP=.8
INDEX=tuple(i for i,k in enumerate(FEATURES) if ":" not in k or
            k.split(":",1)[1] in ("intercept","early","opportunity","baseline_score"))
NAMES=tuple(FEATURES[i] for i in INDEX)
ZERO=(0.,)*len(INDEX)


def clip(x,cap):
    return max(-cap,min(cap,x))


def matrix(options):
    anchor=options[0][1]
    return [tuple(clip(x[i]-anchor[i],1.) for i in INDEX) for _,x in options]


def distribution(x, beta):
    if not 2<=len(x)<=5 or len(beta)!=len(INDEX):
        raise ValueError("Bad legal menu or feature schema")
    weights=[1.-PRIOR_SWITCH]+[PRIOR_SWITCH/(len(x)-1)*exp(
        clip(sum(i*j for i,j in zip(row,beta,strict=True)),RESIDUAL_CAP)) for row in x[1:]]
    s=sum(weights)
    return tuple(y/s for y in weights)


def choose_index(p,u):
    for i,prob in enumerate(p[:-1]):
        if u<prob:
            return i
        u-=prob
    return len(p)-1


def statistics(x,p,index):
    mean=[sum(p_i*v for p_i,v in zip(p,col,strict=True)) for col in zip(*x,strict=True)]
    g=[v-u for v,u in zip(x[index],mean,strict=True)]
    fisher=[sum(p_i*(v-u)**2 for p_i,v in zip(p,col,strict=True))
            for col,u in zip(zip(*x,strict=True),mean,strict=True)]
    return g,fisher


class EpisodeRank:
    def __init__(self,seed,seat,beta,trace):
        self.seed=seed
        self.seat=seat
        self.beta=beta
        self.trace=trace
        self.last_turn=None
        self.eligible=0
        self.g=list(ZERO)
        self.fisher=list(ZERO)
        self.edits=Counter()

    def select(self,bot,v,anchor,locked):
        if (v.seat!=self.seat or self.last_turn==v.turn or locked or
            getattr(bot,"last_certificate",()) or getattr(bot,"last_winning_quote",())):
            return anchor
        options=menu(bot,v,anchor,False)
        if not options:
            return anchor
        self.last_turn=v.turn
        self.eligible+=1
        x=matrix(options)
        p=distribution(x,self.beta)
        # Independent of game dice and policy RNG; same quantile across
        # paired validation arms if they face a decision on the same turn.
        u=Random((self.seed*4+self.seat)*1024+v.turn ^ 0x68A790FE27).random()
        i=choose_index(p,u)
        if self.trace:
            g,d=statistics(x,p,i)
            self.g=[u+v for u,v in zip(self.g,g,strict=True)]
            self.fisher=[u+v for u,v in zip(self.fisher,d,strict=True)]
        if i:
            self.edits[f"{anchor.kind}→{options[i][0].kind}"]+=1
        return options[i][0]
