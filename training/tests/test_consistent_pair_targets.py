import unittest

import training
import train_consistent_pair_targets as t


class ConsistentPairTargetsTest(unittest.TestCase):
    def test_conflict_is_neutral_and_consistent_large_gains_shrink(self):
        y=[[[0,0],[1,0],[1,0]],[[0,0],[1,0],[1,0]],[[0,0],[0,0],[1,0]],[[1,0],[1,0],[1,0]]]
        z=[[[1,0],[0,0],[1,0]],[[0,0],[0,0],[1,0]],[[1,0],[1,0],[1,0]],[[1,0],[1,0],[1,0]]]
        mean,consistent,blocks=t.targets(dict(outcomes=[y,z]))
        self.assertEqual(mean.tolist(),[.125,.5])
        self.assertEqual(consistent.tolist(),[0.,.25])
        self.assertEqual(blocks.tolist(),[[.5,.75],[-.25,.25]])

    def test_negative_agreement_keeps_smaller_loss(self):
        y=[[[1,0],[0,0]]]*4
        z=[[[1,0],[0,0]],*([[[0,0],[0,0]]]*3)]
        _,consistent,_=t.targets(dict(outcomes=[y,z]))
        self.assertEqual(consistent.tolist(),[-.25])

    def test_streams_are_distinct(self):
        row=dict(seed=t.BAND,seat=0,strict=False,step=41)
        self.assertEqual(len({t.key(row,k,n) for k in ("fit-a","fit-b","hold-a","hold-b") for n in range(t.BLOCK)}),16)
