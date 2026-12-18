import unittest
from unittest.mock import patch

import numpy as np
import training
import train_crossed_joint_menus as t


class CrossedJointMenusTest(unittest.TestCase):
    def test_trade_regime_is_not_an_input_and_robust_can_abstain(self):
        model={"ordinary":{"scale":[1.,1.],"joint":[.10,.02]},
               "strict":{"scale":[1.,1.],"joint":[-.01,.02]}}
        with patch.object(t.joint,"inputs",return_value=np.eye(2)):
            self.assertEqual(t.choose({},model),dict(anchor=0,mean=1,robust=0))

    def test_counts_actual_vetoes_and_matched_outcome_changes(self):
        rows=[dict(strict=b,position=dict(tails={
            "ordinary":[[[1,31,0],[0,30,0],[0,30,0]]]*6,
            "strict":[[[0,32,0],[1,30,1],[0,30,0]]]*6})) for b in (False,True)]
        with patch.object(t,"choose",return_value=dict(anchor=0,mean=1,robust=0)):
            results=t.metrics(rows,{})
        for cell in results.values():
            self.assertEqual(cell["crossing"]["strict_veto_tapes"],6)
            self.assertEqual(cell["crossing"]["different_win_vector"],6)
            self.assertEqual(cell["crossing"]["changed_empirical_menu_preference"],1)
            self.assertEqual(cell["halves"]["ordinary"][0]["anchor"],3)
            self.assertEqual(cell["halves"]["strict"][0]["mean"],3)
        self.assertFalse(t.passes(results))
