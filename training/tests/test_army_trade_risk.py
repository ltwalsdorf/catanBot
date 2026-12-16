from dataclasses import replace
import unittest

from planning_army_trade_risk import enabled_probability,multiplier,settings
from simulator import Game,Offer


class ArmyTradeRiskTest(unittest.TestCase):
    def test_new_buy_conditioned_on_maker_affordability(self):
        quote=Offer(1,0,(1,0,0,0,0),(0,0,1,0,0))
        self.assertAlmostEqual(enabled_probability({(1,0,0,1,1):.2,(1,0,1,1,1):.3,(0,0,0,1,1):.5},quote),.4)
        self.assertIsNone(enabled_probability({(0,0,0,1,1):1},quote))

    def test_true_ties_do_not_take_army_from_holder(self):
        v=replace(Game(1).view(),knights_played=(3,2,0,0),army_award=0)
        self.assertEqual(multiplier(v,1,True),.8)
        self.assertGreater(multiplier(replace(v,knights_played=(3,3,0,0)),1,True),1.)
        self.assertEqual(multiplier(v,1,False),1.)
        self.assertEqual(multiplier(replace(v,army_award=1),1,True),.7)

    def test_bad_config(self):
        for x in ({},{"army":1,"cut":.4},{"army":True,"cut":float("nan")}):
            with self.assertRaises(ValueError):settings(x)
