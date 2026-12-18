import unittest
from unittest.mock import patch

import training
import train_diverse_lineup_rank as t


class DiverseLineupRankTest(unittest.TestCase):
    def test_fit_budget_and_trade_regimes_equal(self):
        base=[dict(strict=s,mix="fit",j=i) for s in (False,True) for i in range(t.CAP["fit"])]
        diverse=[dict(strict=s,mix="diverse",j=i) for s in (False,True) for i in range(t.CAP["diverse"])]
        with patch.object(t.learner,"fit",side_effect=lambda r:{"base":r}):
            models=t.fit(base,diverse)
        self.assertEqual(models["base"],base)
        self.assertEqual(len(models["rich"]),len(base))
        for regime in False,True:
            self.assertEqual(sum(r["strict"]==regime for r in models["rich"]),t.CAP["fit"])
            self.assertEqual(sum(r["strict"]==regime and r["mix"]=="diverse" for r in models["rich"]),t.CAP["diverse"])

    def test_hold_boards_are_separate(self):
        self.assertEqual(len(set(t.OFFSETS.values())),3)
        self.assertTrue(all(k in t.PAID for k in ("road","buy","bank")))
