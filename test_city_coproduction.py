import unittest

from planning_city_coproduction import readiness,settings
from simulator import ZERO


class CityCoproductionTests(unittest.TestCase):
    def test_positive_covariance_for_complementary_needed_cards(self):
        goal=(((0,0,0,1,1),1.),)
        both=((ZERO,18),((0,0,0,1,1),18))
        self.assertAlmostEqual(readiness(ZERO,both,goal,True,1),
                               .5+.5/9)
        self.assertAlmostEqual(readiness(ZERO,both,goal,False,1),
                               .25+.25/9+.5/4)

    def test_single_resource_has_same_distribution(self):
        goal=(((1,0,0,0,0),1.),)
        both=((ZERO,18),((1,0,0,1,1),18))
        for n in (1,4):
            self.assertAlmostEqual(readiness(ZERO,both,goal,True,n),
                                   readiness(ZERO,both,goal,False,n))

    def test_scores_saturate_without_spending(self):
        goal=(((0,0,0,1,1),1.),)
        hand=(0,0,0,2,5)
        self.assertEqual(readiness(hand,((ZERO,36),),goal,True),1.)
        self.assertEqual(readiness(hand,((ZERO,36),),goal,False),1.)

    def test_settings(self):
        self.assertEqual(settings({"joint":True,"weight":14}),(True,14))
        with self.assertRaises(ValueError):settings({"joint":True,"weight":float("nan")})
