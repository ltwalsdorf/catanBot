import unittest
import training  # Registers source directories.
from audit_move_rank_coverage import quantile
from planning_move_rank_coverage import decode, proposal
from planning_move_rank_short_proposal import NAMES


class CoverageTests(unittest.TestCase):
    def test_comparators_and_anchor(self):
        heads=((1.,0.),(0.,1.))
        rows=((3.,1.),(4.,.9),(3.5,1.1),(3.1,1.2))
        self.assertEqual(proposal(rows,heads,"guarded"),(2,.5))
        self.assertEqual(proposal(rows,heads,"short_only"),(1,1.))
        self.assertEqual(proposal(rows,heads,"terminal_only")[0],3)
        self.assertEqual(proposal(rows[:1],heads,"guarded"),(0,0.))

    def test_quantile_uses_positive_and_idle_slots(self):
        self.assertEqual(quantile(list(range(10))),8)
        self.assertEqual(quantile([0.]*9+[.5]),0.)
        with self.assertRaises(ValueError):
            quantile([])

    def test_invalid_threshold(self):
        config=dict(short_coefficients=[0.]*len(NAMES), terminal_coefficients=[0.]*len(NAMES))
        for threshold in (-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                decode(dict(config,threshold=threshold))
        self.assertEqual(decode(dict(config,threshold=.25))[1],.25)
