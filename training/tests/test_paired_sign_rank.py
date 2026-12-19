from unittest import TestCase

import numpy as np

from train_paired_sign_rank import fit, gate, metrics, targets


def pos(x, d):
    return dict(x=[x,0.],rollouts=[[[int(v==-1),20],[int(v==1),20]] for v in d])


class PairedSignTest(TestCase):
    def test_reproducible_targets_use_weaker_half(self):
        self.assertEqual(targets(pos(0,[1,1,1,0,0,1,0,0])),(.5,.25))
        self.assertEqual(targets(pos(0,[-1,-1,-1,0,0,-1,0,0])),(-.5,-.25))
        self.assertEqual(targets(pos(0,[1,1,1,0,0,-1,0,0])),(.25,0.))
        self.assertEqual(targets(pos(0,[1,1,0,0,0,0,0,0])),(.25,0.))

    def test_zero_repeat_target_stays_finite(self):
        rows=[dict(strict=b,position=pos(i,[1,1,0,0,-1,0,0,0]))
              for i in range(8) for b in (False,True)]
        model=fit(rows)
        self.assertTrue(np.all(np.isfinite(model["pooled"])))
        self.assertEqual(model["repeat"],[0.,0.,0.])
        for m in metrics(rows,model).values():
            self.assertEqual(m["repeat_edits"],0)
            self.assertEqual(m["pooled_same_count_edits"],0)
            self.assertEqual(m["tapes_conflict"],8)

    def test_matched_count_and_gate_require_both_environments(self):
        rows=[dict(strict=b,position=pos(i,[1,1,0,0,1,0,0,0]))
              for i in range(8) for b in (False,True)]
        results=metrics(rows,fit(rows))
        for m in results.values():
            self.assertEqual(m["repeat_edits"],m["pooled_same_count_edits"])
            self.assertEqual(m["repeat_lift"],m["repeat_first"]+m["repeat_second"])
        self.assertFalse(gate(results))
