from unittest import TestCase

from audit_market_reserve_sensitivity import cuts,metrics
from train_market_reserve import BAND,FIT


class SensitivityTest(TestCase):
    def test_median_cuts_use_training_edits_only(self):
        w=[[0.,1.],[0.,-1.]]
        past=dict(seed=BAND,seat=0,rows=[[1,[1.,.1],True,0],[2,[1.,.3],True,1]])
        future=dict(seed=BAND+FIT,seat=0,rows=[[1,[1.,5.],True,1]])
        self.assertEqual(cuts({"market":[past]},w),cuts({"market":[past,future]},w))

    def test_comparison_uses_same_boards_and_counts_directional_swaps(self):
        w=[[0.,1.],[0.,-1.]]
        rows=[dict(seed=BAND,seat=0,rows=[[1,[1.,1.],True,0],[3,[1.,-1.],True,1]])]
        got=metrics(rows,w,[.5,.5])
        self.assertEqual(got['actions']['market_only'],1)
        self.assertEqual(got['actions']['state_only'],1)
        self.assertEqual(got['different_boards'],1)
        self.assertGreater(got['brier_board_gain'],0)
