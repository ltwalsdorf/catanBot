import unittest

import numpy as np

from train_pressure_trade_wait_rank import CELLS, features, jobs, weights


class PressureTradeWaitRankTests(unittest.TestCase):
    def test_urgent_weighting_uses_same_rows_but_different_mass(self):
        rows=[dict(strict=s,key=k,urgent=u) for s in (False,True) for k in CELLS for u in (False,True)]
        c={s:{k:dict(urgent_games=2,games=10) for k in CELLS} for s in ("0","1")}
        np.testing.assert_allclose(weights(rows,c,False),[.20,.05]*4)
        np.testing.assert_allclose(weights(rows,c,True),[.125]*8)

    def test_pressure_features_do_not_read_urgency_or_terminal_label(self):
        r=dict(seat=1,position=dict(scores=[8,7,5,6],score_gap=-2,contrast=[1,-1]))
        self.assertEqual(features(r),features({**r,"urgent":True,"outcomes":"irrelevant"}))

    def test_independent_boards_and_no_sample_reuse(self):
        self.assertFalse({k[0] for _,k in jobs("fit")}&{k[0] for _,k in jobs("hold")})
