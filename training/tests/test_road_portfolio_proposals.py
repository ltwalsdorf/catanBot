import unittest

import training
import train_road_portfolio_proposals as t


class RoadPortfolioProposalsTest(unittest.TestCase):
    def test_hold_boards_disjoint(self):
        d=t.schedule(t.BAND)
        self.assertFalse({x[0] for x in d["fit"]}&{x[0] for x in d["hold"]})
        self.assertEqual(len(d["hold"]),528)

    def test_rank_falls_back_with_no_gain(self):
        m={"arms":[{"x":[0.]*len(t.FEATS)}]*3}
        n=1+len(t.FEATS)
        self.assertEqual(t.decide(m,dict(scale=[1.]*n,coeff=[0.]*n)),0)

    def test_proposal_vectors_keep_cost_and_state_matched(self):
        m={"arms":[{"x":[1.]*len(t.FEATS)},{"x":[3.]*len(t.FEATS)},{"x":[2.]*len(t.FEATS)}]}
        self.assertEqual(t.x(m,2),[1.]*(1+len(t.FEATS)))
