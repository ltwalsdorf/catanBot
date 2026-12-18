import unittest

import training
import train_paid_bank_once as t


class PaidBankOnceTest(unittest.TestCase):
    def test_nontriggered_games_count_in_full_game_rate(self):
        rows=[]
        for strict in (False,True):
            rows.extend([dict(strict=strict,seed=100,step=12,direction="bank>road",outcomes=[[0,30],[1,36]]),
                         dict(strict=strict,seed=106,step=None,direction=None,outcomes=[[1,21],[1,21]])])
        s=t.stats(rows,100)
        self.assertEqual(s["ordinary"]["gain"],.5)
        self.assertEqual(s["ordinary"]["balanced_halves"],[1,0])
        self.assertFalse(t.passes(s))
