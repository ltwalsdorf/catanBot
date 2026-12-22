"""Frozen wide-corpus utility selector; at most one intervention per game.

This is an experimental Python policy helper, not a published browser bot.
"""
import numpy as np
from simulator import Action
from train_expert_disagreement import locked
from train_wide_economic_corpus import KINDS, STAGES, features, menu


def predict(p, model, head, margin):
    f=features(p,head)
    scores=(f-f[0])/np.asarray(model[head]["scale"])@np.asarray(model[head]["weights"])
    i=max(range(1,len(scores)),key=lambda i:(scores[i],-i))
    return i if scores[i]>=margin else 0


class Once:
    """Intervene at first eligible family/stage with a predicted benefit.

    Caller chooses the incumbent move, with protected state observed both
    before and after that choice; one state object is created for each game.
    """
    def __init__(self,model,nominee):
        self.model=model
        self.nominee=nominee
        self.seen=set()
        self.edits=[]

    def choose(self,b,v,a,step,guard):
        if (self.nominee is None or self.edits or guard or locked(b)
            or a.kind not in KINDS or v.phase!="main" or not 3<=v.scores[v.seat]<=8
            or max(v.scores)>=9):
            return a
        group=a.kind+":"+STAGES[int(v.scores[v.seat]>=6)]
        if group in self.seen:
            return a
        p=menu(b,v,a,step)
        if p is None:
            return a
        self.seen.add(group)
        i=predict(p,self.model,self.nominee["head"],self.nominee["margin"])
        if i==0:
            return a
        alternative=Action(p["actions"][i][0],tuple(p["actions"][i][1]))
        if alternative==a or alternative not in v.actions:
            raise ValueError("Expected an actually different legal move")
        self.edits.append(dict(step=step,turn=v.turn,actions=p["actions"],selected=i))
        return alternative
