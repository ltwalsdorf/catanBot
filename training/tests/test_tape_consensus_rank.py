import unittest

from train_tape_consensus_rank import committee, evaluate, clears_gate


class TapeConsensusTest(unittest.TestCase):
    def test_control_matches_each_stratum_and_both_halves(self):
        rows = []
        for strict in (False,True):
            for bucket in ("near:paid","far:wait"):
                for seed,x in enumerate(((2,0),(1,1),(0,1))):
                    rows.append(dict(strict=strict,bucket=bucket,seed=seed,seat=0,
                                     position=dict(x=x,rollouts=[[[0],[1]],[[1],[0]]])))
        def head(w):
            return dict(center=[0,0],scale=[1,1],weights=[0,*w])
        results = evaluate(rows,dict(pooled=head([1,0]),first=head([0,1]),second=head([0,1])))
        for v in results.values():
            self.assertEqual(v["exclusive"],2)
            self.assertEqual(v["consensus_edits"],v["matched_edits"])
            self.assertEqual(v["wins"]["consensus"],[2,4])
            self.assertEqual(v["wins"]["matched"],[2,4])
        self.assertFalse(clears_gate(results))

    def test_heads_use_separate_tape_halves(self):
        rows = [dict(position=dict(x=[i],rollouts=[[[0],[1]],[[0],[1]],[[1],[0]],[[1],[0]]]))
                for i in range(3)]
        m=committee(rows)
        self.assertGreater(m["first"]["weights"][0],0)
        self.assertLess(m["second"]["weights"][0],0)
        self.assertEqual(m["pooled"]["weights"][0],0)
