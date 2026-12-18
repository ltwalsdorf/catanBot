import unittest

import training
import train_same_victim_field_pressure as t


class SameVictimFieldPressureTest(unittest.TestCase):
    def test_hold_boards_disjoint(self):
        d=t.schedule(t.BAND)
        self.assertFalse({x[0] for x in d["fit"]}&{x[0] for x in d["hold"]})
        self.assertEqual(len(d["hold"]),480)

    def test_rank_falls_back_with_no_gain(self):
        m={"arms":[{"x":[0.]*len(t.FEATS)}]*3}
        n=1+len(t.FEATS)
        self.assertEqual(t.decide(m,dict(scale=[1.]*n,coeff=[0.]*n)),0)

    def test_noise_in_later_finishes_not_charged_by_terminal_head(self):
        n=len(t.FEATS)
        m={"arms":[{"x":[0.]*n},{"x":[1.]+[0.]*(n-1)},{"x":[-1.]+[0.]*(n-1)}]}
        r=dict(menu=m,outcomes=[[dict(win=0,leader_finish=0),
                                 dict(win=0,leader_finish=1),
                                 dict(win=0,leader_finish=0)]])
        self.assertTrue(all(x==0 for x in t.fit([r],0.)["coeff"]))
        self.assertTrue(any(x!=0 for x in t.fit([r],.25)["coeff"]))
