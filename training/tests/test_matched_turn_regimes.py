import unittest
from types import SimpleNamespace

import numpy as np
import training
from collect_turn_plan_rank import set_trading_regime
from fit_matched_turn_regimes import data, compare
from train_discard_horizon import Conservative


class MatchedRegimeTests(unittest.TestCase):
    def test_wrapping_keeps_bot_identity_and_focal_untouched(self):
        originals=[object() for _ in range(4)]
        sim=SimpleNamespace(bots=originals.copy())
        set_trading_regime(sim,2,True)
        self.assertIs(sim.bots[2],originals[2])
        self.assertTrue(all(isinstance(sim.bots[i],Conservative) and sim.bots[i].bot is originals[i]
                            for i in (0,1,3)))
        set_trading_regime(sim,2,False)
        self.assertEqual(sim.bots,originals)

    def test_contrasts_ordered_by_continuation_not_source(self):
        def variant(win):
            return dict(macro=dict(plan=["same"],labels=[dict(win=win)]*8),
                        incumbent=dict(plan=["i"],labels=[dict(win=0)]*8),
                        first_only=dict(plan=["f"],labels=[dict(win=1)]*8))
        rows=data([dict(seed=1,strict=True,position=dict(features=[0],arms=variant(0),flipped=variant(1)))])
        np.testing.assert_array_equal(rows[0][2][0],[1,0,0,-1])
        self.assertEqual(compare(rows,np.array([[.05,.05,.05,-.01]]))["edited_positions"],0)
