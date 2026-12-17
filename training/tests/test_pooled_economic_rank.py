import unittest
from copy import deepcopy
import training
import train_pooled_economic_rank as t


class PooledRankTest(unittest.TestCase):
    def sample(self):
        return dict(seed=3,order=0,seat=1,strict=False,step=10,turn=20,archive="325",
                    origin=["runner"],actions=[["end",[]],["buy",[]]],tapes=[31],
                    outcomes=[[[0,60],[1,64]]])

    def test_duplicates_merge_provenance_but_not_outcomes(self):
        a=self.sample(); b=deepcopy(a)
        b["origin"]=["later"]
        c=t.merge([a,b])
        self.assertEqual(len(c),1)
        self.assertEqual(c[0]["origin"],["later","runner"])
        self.assertEqual(len(c[0]["tapes"]),1)

    def test_conflicting_duplicate_rejected(self):
        a=self.sample(); b=deepcopy(a)
        b["outcomes"][0][1][0]=0
        with self.assertRaises(ValueError):
            t.merge([a,b])

    def test_reversed_anchor_is_not_same_contrast(self):
        a=self.sample(); b=deepcopy(a)
        b["actions"].reverse()
        self.assertEqual(len(t.merge([a,b])),2)
