import unittest

from train_road_commitment_uncertainty import BOTH, SET, fund, utility


class RoadCommitmentUncertaintyTests(unittest.TestCase):
    def test_exact_recipe_does_not_require_liquid_bank(self):
        self.assertTrue(fund(BOTH,(0,)*5,BOTH,(4,)*5))
        self.assertFalse(fund(SET,(0,)*5,BOTH,(4,)*5))

    def test_exchange_reserves_recipe_payment_and_checks_stock(self):
        hand=(5,1,1,0,0)
        self.assertTrue(fund(hand,(0,0,0,1,0),SET,(4,)*5))
        self.assertFalse(fund(hand,(0,)*5,SET,(4,)*5))
        self.assertFalse(fund((4,1,1,0,0),(0,0,0,1,0),SET,(4,)*5))
        self.assertTrue(fund((4,1,1,0,0),(0,0,0,1,0),SET,(3,4,4,4,4)))

    def test_projection_does_not_double_count_same_roll(self):
        self.assertAlmostEqual(utility([8,10],[(5,True,True),(4,True,False)]),(5*8.5+4*8)/36)
        self.assertEqual(utility([8,10],[(5,False,False)]),0)
