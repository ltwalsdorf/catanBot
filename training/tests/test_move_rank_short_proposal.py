import unittest
import training  # Registers source directories.
from planning_move_rank_short_proposal import NAMES, select, settings


class ShortProposalTest(unittest.TestCase):
    def test_guard_falls_through_to_next_eligible(self):
        rows=((0.,0.),(1.,-.5),(.4,0.),(.2,1.))
        heads=((1.,0.),(0.,1.))
        self.assertEqual(select(rows,heads),2)
        self.assertEqual(select(rows,heads,False),1)

    def test_keep_anchor_if_no_supported_gain(self):
        rows=((2.,1.),(2.1,1.),(2.5,.95))
        self.assertEqual(select(rows,((1.,0.),(0.,1.))),0)
        self.assertEqual(select(rows[:1],((1.,0.),(0.,1.))),0)

    def test_subtract_anchor_and_stable_tie(self):
        rows=((8.,3.),(8.5,3.),(8.5,4.))
        self.assertEqual(select(rows,((1.,0.),(0.,1.))),1)

    def test_validate_heads(self):
        z=[0.]*len(NAMES)
        self.assertEqual(settings(dict(short_coefficients=z,terminal_coefficients=z)),(tuple(z),tuple(z)))
        for bad in (z[:-1],[float("nan")]+z[1:]):
            with self.assertRaises(ValueError):
                settings(dict(short_coefficients=bad,terminal_coefficients=z))
