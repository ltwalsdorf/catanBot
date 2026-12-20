"""Check the production hedge only rewards genuinely independent dice."""
import unittest

from train_road_dice_hedge_rank import NUMBERS, incremental


def empty():
    return {n:[0]*5 for n in NUMBERS}


class RoadDiceHedgeTest(unittest.TestCase):
    def test_equal_pips_on_two_dice_keep_yield_after_a_shock(self):
        clustered, split = empty(), empty()
        clustered[6][0]=8
        split[6][0]=split[8][0]=4
        self.assertAlmostEqual(incremental(empty(),clustered),incremental(empty(),split))
        self.assertEqual(incremental(empty(),clustered,6),0)
        self.assertGreater(incremental(empty(),split,6),0)

    def test_marginal_gain_favors_scarce_resource(self):
        base, surplus, scarce = empty(), empty(), empty()
        base[8][0]=10
        surplus[6][0]=scarce[6][1]=5
        self.assertGreater(incremental(base,scarce),incremental(base,surplus))

    def test_stress_removes_same_number_from_both_portfolios(self):
        base, split = empty(), empty()
        base[6][0]=10
        split[6][0]=split[8][0]=4
        self.assertAlmostEqual(incremental(base,split,6),incremental(empty(),split,6))
