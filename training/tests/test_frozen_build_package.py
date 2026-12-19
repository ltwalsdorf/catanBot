import unittest
from audit_frozen_build_package import frozen_inputs,intervals,jobs,passes,summary


class FrozenBuildPackageTest(unittest.TestCase):
    def test_package_checkpoint_is_pinned_and_independent(self):
        pins,champion,graph=frozen_inputs()
        self.assertEqual(len(pins),4)
        self.assertTrue(champion and graph)
        panel=jobs()
        self.assertEqual(len(panel),144*8)
        self.assertEqual(len(set(panel)),len(panel))

    def test_releases_require_both_distinct_comparisons_and_pooled_bound(self):
        good=dict(games=100,anchor={"wins":40},first_only={"wins":42},commit={"wins":43})
        ci={"pooled_anchor":{"lower":.01}}
        self.assertTrue(passes({"ordinary":good,"strict":good},ci))
        self.assertFalse(passes({"ordinary":good,"strict":{**good,"first_only":{"wins":43}}},ci))
        self.assertFalse(passes({"ordinary":good,"strict":{**good,"anchor":{"wins":42}}},ci))
        self.assertFalse(passes({"ordinary":good,"strict":good},{"pooled_anchor":{"lower":0}}))

    def test_board_resampling_keeps_same_board_games_together(self):
        rows=[dict(seed=i,strict=s,trigger=None,counts=[[0,0]]*3,
                  outcomes=[[0,0,60],[0,0,60],[i,0,60]])
              for i in (0,1) for s in (False,True) for seat in range(4)]
        d=intervals(rows)
        self.assertEqual(d["ordinary_anchor"],{"delta":4,"gain":.5,"lower":0.,"upper":1.})
        self.assertEqual(d["pooled_first_only"],{"delta":8,"gain":.5,"lower":0.,"upper":1.})
        self.assertEqual(summary(rows)["strict"]["commit"]["wins"],4)
