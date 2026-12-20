from collections import Counter
import unittest

import train_buy_wait_race_value as lab


class BuyWaitObjectiveTest(unittest.TestCase):
    def test_disjoint_balanced_boards(self):
        fit,hold=lab.keys("fit"),lab.keys("hold")
        self.assertFalse({r[0] for r in fit}&{r[0] for r in hold})
        self.assertEqual(set(Counter(r[1:] for r in fit).values()),{10})
    def test_race_and_own_have_different_sign(self):
        a=[0,30,[[0,0],[0,0]]]
        b=[0,30,[[1,-1],[2,-2]]]
        self.assertEqual(lab.signal(a,b,"terminal"),0.)
        self.assertEqual(lab.signal(a,b,"own"),.18)
        self.assertEqual(lab.signal(a,b,"race"),-.18)
        self.assertEqual(lab.signal(b,a,"race"),.18)
