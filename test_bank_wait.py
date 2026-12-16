from unittest import TestCase
from planning_bank_wait import future,portfolio,settings
from simulator import COSTS

class BankWaitTests(TestCase):
    def test_deterministic_four_rolls(self):
        hand=(0,0,0,1,1)
        d=(((0,0,1,0,0),36),)
        goals=((COSTS["buy"],1.0),)
        for joint in (True,False):
            self.assertEqual(future(hand,d,goals,joint),1.)

    def test_exact_distribution_changes_nonlinear_progress(self):
        h=(0,0,0,2,2);goals=((COSTS["city"],5.),)
        d=(((0,0,0,0,1),9),((0,0,0,0,0),27))
        all_funded=1-(27/36)**4
        self.assertAlmostEqual(future(h,d,goals,True),5*all_funded+1.25*(1-all_funded))
        self.assertEqual(future(h,d,goals,False),5.)
        self.assertEqual(portfolio(h,goals),1.25)

    def test_invalid_settings(self):
        self.assertEqual(settings({"joint":True,"cut":.12}),(True,.12))
        for c in ({}, {"joint":1,"cut":.12},{"joint":True,"cut":float("nan")}):
            with self.assertRaises(ValueError):
                settings(c)
