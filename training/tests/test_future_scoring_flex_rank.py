import unittest
from types import SimpleNamespace

from simulator import Action
import train_future_scoring_flex_rank as job


class PointFlexTest(unittest.TestCase):
    def view(self,**kw):
        d=dict(phase="main",offer=None,seat=0,army_award=None,road_award=None,
               knights_played=(2,1,2,0),roads=(None,)*72,
               actions=(Action("city",(1,)),Action("settlement",(3,)),Action("knight")))
        d.update(kw)
        return SimpleNamespace(**d)

    def test_legal_classes_and_army_rule(self):
        self.assertEqual(job.route_mask(self.view()),11)
        self.assertEqual(job.route_mask(self.view(knights_played=(2,1,3,0),army_award=2)),3)
        self.assertEqual(job.route_mask(self.view(phase="roll")),0)
        self.assertEqual(job.route_mask(self.view(offer=object())),0)

    def test_not_the_union_across_different_turns(self):
        self.assertEqual(job.outcomes([0,36,[[20,1],[24,8]]]),(0,1,0))
        self.assertEqual(job.outcomes([1,36,[[20,1],[24,10]]]),(1,1,1))
        self.assertEqual(job.outcomes([1,36,[]]),(1,0,0))

    def test_exact_terminal_replay_equivalence(self):
        from train_recent_pooled_economic_rank import branch as terminal
        init,_=job.setup()
        job.core.core.init(*init)
        keys=job.jobs("fit")[0]
        r=job.census(keys)
        for keys in job.jobs("fit")[:24]:
            if r["menus"]:
                break
            r=job.census(keys)
        self.assertTrue(r["menus"])
        p=next(iter(r["menus"].values()))
        sim=job.core.source(*(r[k] for k in job.KEYS))
        for i in range(p["step"]+1):
            bot,v=sim.decision()
            a=bot.choose(v)
            if i<p["step"]:
                sim.advance(a)
        k=job.design.tapes({**r,"position":p},1)[0]
        actual=job.branch(sim,a,k,r["seat"],p["turn"])
        self.assertEqual(actual[:2],terminal(sim,a,k,r["seat"]))
        self.assertEqual(actual,job.branch(sim,a,k,r["seat"],p["turn"]))
