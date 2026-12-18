import unittest

import training
import train_port_receipt_joint_rank as t


class PortReceiptJointRankTest(unittest.TestCase):
    def test_hold_boards_disjoint(self):
        d=t.schedule(t.BAND)
        self.assertFalse({x[0] for x in d["fit"]}&{x[0] for x in d["hold"]})
        self.assertEqual(len(d["hold"]),720)

    def test_rank_falls_back_with_no_gain(self):
        m={"arms":[{"x":[0.]*len(t.FEATS)}]*3}
        n=1+len(t.FEATS)
        self.assertEqual(t.decide(m,dict(scale=[1.]*n,coeff=[0.]*n)),0)

    def test_joint_probability_preserves_coupled_production(self):
        counts=(((0,0,0,0,0),648),((1,1,0,0,0),648))
        j,m=t.probability(counts,((1,1,0,0,0),None,(0,0,0,0,0)))
        self.assertEqual(j,[.5,0.,1.])
        self.assertEqual(m,[.25,0.,1.])

    def test_joint_probability_accounts_for_exclusive_rolls(self):
        counts=(((1,0,0,0,0),648),((0,1,0,0,0),648))
        j,m=t.probability(counts,((1,1,0,0,0),))
        self.assertEqual(j,[0.])
        self.assertEqual(m,[.25])
