import unittest
from planning_robber_discard_relief import loss,settings


class RobberDiscardReliefTests(unittest.TestCase):
    def test_eighth_card_changes_first_seven_discard(self):
        no=((0,30),)
        self.assertAlmostEqual(loss(8,1,no)-loss(7,1,no),4/6)
        self.assertAlmostEqual(loss(8,3,no)-loss(7,3,no),4*(1-(5/6)**3))

    def test_guaranteed_nonseven_gain_erases_the_eighth_card_advantage_next_roll(self):
        no=((0,30),)
        one=((1,30),)
        self.assertAlmostEqual(loss(8,2,one)-loss(7,2,one),4/6)
        self.assertGreater(loss(8,2,no)-loss(7,2,no),4/6)

    def test_odd_to_even_does_not_change_immediate_discard_count(self):
        self.assertEqual(loss(9,1,((0,30),))-loss(8,1,((0,30),)),0.)

    def test_invalid_weight(self):
        with self.assertRaises(ValueError):settings({"payout":True,"weight":float("nan")})
