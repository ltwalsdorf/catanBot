import unittest
from planning_knight_roll_boundary import delta,project,settings
from simulator import ZERO


class KnightRollBoundaryTests(unittest.TestCase):
    def test_seventh_card_is_safe_and_eighth_triggers_half(self):
        goals=(((0,0,0,2,3),1.),)
        self.assertAlmostEqual(project((2,0,0,2,3),goals,True),1.+7*.055)
        self.assertAlmostEqual(project((3,0,0,2,3),goals,True),.25+4*.055)

    def test_exact_v_nominal_accounts_for_stolen_card_on_seven(self):
        hand=(2,0,0,2,3);goals=(((0,0,0,2,3),1.),)
        rows=(ZERO,)*11
        exact=delta(hand,rows,rows,((0,1.),),goals,True)
        nominal=delta(hand,rows,rows,((0,1.),),goals,False)
        self.assertLess(exact,0.)
        self.assertAlmostEqual(nominal,5/6*.055)

    def test_settings(self):
        self.assertEqual(settings({"exact":True,"weight":28}),(True,28))
        with self.assertRaises(ValueError):settings({"exact":False,"weight":float("inf")})
