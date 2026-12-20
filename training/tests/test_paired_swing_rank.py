import unittest
import numpy as np
import train_paired_swing_rank as j


class PairedSwingTest(unittest.TestCase):
    def test_rescues_spoils_and_both_tie_types(self):
        p={"rollouts":[[[0],[1]],[[1],[0]],[[0],[0]],[[1],[1]],[[0],[1]]]}
        np.testing.assert_allclose(j.classes(p),[.2,.4,.4])

    def test_head_output_is_a_distribution(self):
        rows=[{"position":{"x":[x],"rollouts":labels}} for x,labels in
              ((-1,[[[1],[0]],[[1],[1]]]),(1,[[[0],[1]],[[0],[0]]]))]
        m=j.fit_models(rows)
        a,b=(j.forecast(m,[x]) for x in (-1,1))
        self.assertAlmostEqual(a.sum(),1.)
        self.assertAlmostEqual(b.sum(),1.)
        self.assertGreater(a[0],b[0])
        self.assertGreater(b[2],a[2])

    def test_matching_is_by_cell_and_uses_only_predictions(self):
        rows=[]
        for strict in (False,True):
            for k in ("paid","wait"):
                for x in (-1,1):
                    rows.append(dict(strict=strict,bucket=k,position=dict(x=[x],rollouts=[[[0],[1]],[[0],[1]]])))
        m=dict(ridge=dict(center=[0],scale=[1],weights=[0,1]),softmax=[[0,0,0],[2,0,-2]],null=[0,0,1])
        r=j.metrics(rows,m)
        self.assertEqual(r["0"]["exclusive"],2)
        self.assertEqual(r["1"]["matched_edits"],r["1"]["softmax_edits"])
        self.assertFalse(j.clears(r))
