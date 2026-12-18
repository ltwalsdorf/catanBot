from types import SimpleNamespace
import unittest
from unittest.mock import patch

import training
import train_plenty_paid_pair_rank as t


class PlentyPaidPairRankTest(unittest.TestCase):
    def test_buy_requires_nonempty_deck_and_exact_bundle(self):
        funded=t.COSTS["buy"]
        with patch.object(t,"steps",return_value=()):
            v=SimpleNamespace(seat=0,board=None,development_remaining=1)
            self.assertEqual(list(t.feasible(v,SimpleNamespace(hand=funded))),[t.Action("buy")])
            self.assertEqual(list(t.feasible(v,SimpleNamespace(hand=funded),False)),[])
            self.assertEqual(list(t.feasible(v,SimpleNamespace(hand=(0,)*5))),[])

    def test_schedule_separates_fit_and_hold(self):
        j=t.schedule(t.BAND)
        self.assertEqual(len(j["fit"]),816)
        self.assertFalse({r[0] for r in j["fit"]}&{r[0] for r in j["hold"]})

    def test_selector_retains_exact_incumbent_at_flat_scores(self):
        d={"arms":[{"x":[0.]*len(t.FEATS)}]*3}
        n=1+len(t.FEATS)
        self.assertEqual(t.decide(d,dict(scale=[1.]*n,coeff=[0.]*n)),0)
