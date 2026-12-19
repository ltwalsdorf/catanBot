import unittest
from types import SimpleNamespace
from unittest.mock import patch

from train_knight_production_release import receipt,select,fit,metrics


class KnightProductionReleaseTest(unittest.TestCase):
    def test_unblocking_one_claim_can_empty_bank_for_both(self):
        v=SimpleNamespace(board=SimpleNamespace(numbers=(6,6),resources=(0,0)),
                          buildings=((0,2),(1,1)),seat=0,bank=(2,3,3,3,3))
        with patch("train_knight_production_release.TILES",((0,),(1,))):
            self.assertEqual(receipt(v,6,1),[2,0,0,0,0])
            self.assertEqual(receipt(v,6,-1),[0,0,0,0,0])

    def test_ranker_can_prefer_contingent_without_forcing_a_knight(self):
        p=dict(x=[1]+[0]*12,anchor="roll",number=6)
        rows=[dict(position=p,strict=False,outcomes=[[[0,0,0,6],[0,0,0,6],[1,0,0,6]]]*8)]
        m=fit(rows)
        self.assertEqual(select(p,m,"exact"),2)
        out=metrics(rows,m)["0"]
        self.assertEqual((out["exact"],out["exact_forced"],out["exact_matching_roll"]),(8,0,8))
