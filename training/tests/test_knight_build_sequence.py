import unittest

import training
import train_knight_build_sequence as t


class KnightBuildSequenceTest(unittest.TestCase):
    def test_schedule_balanced_and_disjoint(self):
        d=t.schedule(t.BAND)
        for p in d.values():
            self.assertEqual(len(p),480)
            self.assertTrue(all(sum(r[1]==i for r in p)==80 for i in range(6)))
        self.assertFalse({r[0] for r in d["fit"]}&{r[0] for r in d["hold"]})

    def test_select_has_incumbent_fallback(self):
        x={"x":[0.]*len(t.FEATS)}
        l=2+2*len(t.FEATS)
        self.assertEqual(t.selection(x,dict(scale=[1.]*l,coeff=[0.]*l)),0)
        self.assertEqual(t.selection(x,dict(scale=[1.]*l,coeff=[0.,.3]+[0.]*(l-2))),2)

    def test_plan_does_not_duplicate_source_game(self):
        slots={k:dict(step=5,digest="x",token=1) for k in ("knight-first","build-first")}
        plan=t.plan([dict(slots=slots,job=[1,0,0,False])],2)
        self.assertEqual(sum(map(len,plan.values())),1)
