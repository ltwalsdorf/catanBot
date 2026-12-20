import unittest

import numpy as np

from train_menu_relative_rank import contrasts, metrics, picked, scores


class MenuRelativeRankTest(unittest.TestCase):
    def test_counterfactual_contrast_subtracts_actions_and_outcomes(self):
        p={"x":[[2.,1.],[1.,3.],[4.,2.]],"rollouts":[[[1,40],[0,40],[1,41]],[[0,37],[0,38],[1,38]]]}
        [(f,y)]=contrasts(p,[(1,2)])
        np.testing.assert_array_equal(f,[3.,-1.])
        self.assertEqual(y,1.)

    def test_relative_scores_ignore_features_common_to_all_actions(self):
        model={"scale":[1.,2.],"weights":{"anchored":[.2,.4]}}
        a={"x":[[0.,0.],[1.,3.],[2.,0.]]}
        b={"x":[[1.,2.],[2.,5.],[3.,2.]]}
        np.testing.assert_array_equal(scores(a,model,"anchored"),scores(b,model,"anchored"))
        self.assertEqual(picked(scores(a,model,"anchored")),1)

    def test_edit_matched_reference_keeps_budget_not_choices(self):
        m={"scale":[1.,1.],"weights":{"anchored":[0.,1.],"pairwise":[1.,0.]}}
        p={"x":[[0.,0.],[1.,0.],[0.,1.]],"rollouts":[[[0,40],[1,39],[0,38]]]}
        c=metrics([{"strict":False,"position":p}],m)["0"]
        self.assertEqual((c["matched_edits"],c["pairwise_edits"]), (1,1))
        self.assertEqual(c["different_alternative"],1)
        self.assertEqual((c["matched"],c["pairwise"]), (0,1))
