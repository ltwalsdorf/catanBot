import unittest

from planning_settlement_port_use import dist,ready,settings
from simulator import COSTS,ZERO


class SettlementPortUseTests(unittest.TestCase):
    def test_two_for_one_only_when_payment_is_surplus(self):
        h=(2,0,0,2,2);goals=((COSTS["city"],1.),);full=(True,)*5
        self.assertGreater(ready(h,goals,(2,4,4,4,4),full),0.)
        self.assertEqual(ready(h,goals,(4,4,4,4,4),full),0.)
        self.assertEqual(ready(h,goals,(4,4,4,2,4),full),0.)
        self.assertEqual(ready(h,goals,(2,4,4,4,4),(True,)*4+(False,)),0.)

    def test_direct_build_beats_equivalent_maritime_route(self):
        h=(2,0,0,2,3);goals=((COSTS["city"],1.),)
        self.assertEqual(ready(h,goals,(2,4,4,4,4),(True,)*5),1.)

    def test_finite_receipt_distribution_saturates(self):
        x=dict(dist(ZERO,((ZERO,18),((2,0,0,0,0),18)),(4,0,0,0,0)))
        self.assertAlmostEqual(sum(x.values()),1.)
        self.assertAlmostEqual(x[(4,0,0,0,0)],.5)

    def test_settings(self):
        self.assertEqual(settings({"acquire":True,"weight":18}),(True,18))
        with self.assertRaises(ValueError):settings({"acquire":True,"weight":float("nan")})
