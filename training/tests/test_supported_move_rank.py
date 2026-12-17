import unittest
from unittest.mock import patch
import training
import train_supported_move_rank as t


class SupportedRankTest(unittest.TestCase):
    def test_neighborhood_needs_independent_support_in_both_regimes(self):
        row=dict(boards=6,mean=.4,stdev=.1)
        with patch.object(t,"neighborhood",return_value="x"),patch.object(t,"linear",return_value=.2):
            self.assertEqual(t.assess({}, {}, {"compact":{},"supports":{"x":{"True":row}}}),(.2,None))
            both={"True":row,"False":dict(row,boards=5)}
            self.assertEqual(t.assess({}, {}, {"compact":{},"supports":{"x":both}}),(.2,None))

    def test_worse_regime_limits_score(self):
        row=dict(boards=12,mean=.4,stdev=.1)
        with patch.object(t,"neighborhood",return_value="x"),patch.object(t,"linear",return_value=.2):
            high=t.assess({}, {}, {"compact":{},"supports":{"x":{"True":row,"False":row}}})[1]
            low=t.assess({}, {}, {"compact":{},"supports":{"x":{"True":row,"False":dict(row,mean=-.1)}}})[1]
            self.assertGreater(high,t.MARGIN)
            self.assertLess(low,t.MARGIN)

    def test_empty_coverage_never_opens_labels(self):
        r,yes=t.coverage([])
        self.assertFalse(yes)
        self.assertEqual(r["strict"]["gated_boards"],0)
