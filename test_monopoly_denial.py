from unittest import TestCase
from planning_monopoly_denial import interruption,lost_project,settings
from simulator import COSTS

class MonopolyDenialTests(TestCase):
    def test_mean_can_miss_funded_rare_hand(self):
        goals=((COSTS["city"],1.),(COSTS["buy"],.38))
        h={(0,0,0,2,3):.25,(1,1,1,1,1):.75}
        self.assertEqual(interruption(h,goals,4,False),0.)
        self.assertAlmostEqual(interruption(h,goals,4,True),.25+.75*.38)

    def test_second_project_reduces_interruption(self):
        goals=((COSTS["city"],1.),(COSTS["settlement"],1.))
        self.assertEqual(lost_project((1,1,1,2,3),goals,4),0.)
        self.assertEqual(lost_project((0,0,0,2,3),goals,4),1.)

    def test_invalid_config(self):
        self.assertEqual(settings({"posterior":True,"weight":4.}),(True,4.))
        with self.assertRaises(ValueError):
            settings({"posterior":True,"weight":float("inf")})
