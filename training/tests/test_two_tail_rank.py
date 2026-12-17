import unittest
from types import SimpleNamespace
import training
import train_two_tail_rank as t


class Observer:
    def observe(self,observation):
        pass


class TailRankTest(unittest.TestCase):
    def test_tail_switch_rebinds_observer_without_replacing_rivals(self):
        previous,new,rival=Observer(),Observer(),Observer()
        sim=SimpleNamespace(bots=[previous,rival],observers=[(0,previous.observe),(1,rival.observe)],
                            observer_seats=(0,1))
        t.install_tail(sim,new,0)
        self.assertIs(sim.bots[0],new)
        self.assertIs(sim.bots[1],rival)
        self.assertIs(sim.observers[0][1].__self__,new)
        self.assertIs(sim.observers[1][1].__self__,rival)
        self.assertEqual(sim.observer_seats,(0,1))

    def test_missing_matched_coverage_suppresses_outcomes(self):
        report,selected=t.schedule({"fit":[],"hold":[]})
        self.assertFalse(report["directions"])
        self.assertFalse(selected)

    def test_gate_requires_both_continuations(self):
        h={"robust":4,"anchor":3,"single":3}
        v={"edits":{"robust":6},"halves":[h,h]}
        self.assertTrue(t.ready({"ordinary":{"incumbent":v,"predecessor":v}}))
        w=dict(v,halves=[h,dict(h,robust=3)])
        self.assertFalse(t.ready({"ordinary":{"incumbent":v,"predecessor":w}}))
