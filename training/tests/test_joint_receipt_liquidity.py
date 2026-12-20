import unittest

import train_joint_receipt_liquidity as job


class JointReceiptLiquidityTest(unittest.TestCase):
    def test_removed_odds_dimensions_leave_other_fit_features_unchanged(self):
        x=list(range(8))
        rows=[{"position":{"x":[x,x],"rollouts":[[[0,30],[1,31],[1,31]]]}}]
        saved=repr(rows)
        heads=job.fit_heads(rows)
        self.assertEqual(len(heads["donor"]["center"]),8)
        self.assertEqual(heads["no_odds"]["center"],x[:-4])
        self.assertEqual(repr(rows),saved)

    def test_odds_arm_must_beat_ablation(self):
        t=dict(graph_edits=5,graph=20,anchor=10,fixed_score=10,fixed_graph=10,score=10,matched=10,
               graph_first=2,graph_second=2,no_odds=19,no_odds_matched=18)
        self.assertFalse(job.gate({"0":{"total":t}}))
        t["no_odds"]=18
        self.assertTrue(job.gate({"0":{"total":t}}))
