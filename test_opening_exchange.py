from types import SimpleNamespace
import unittest

from planning_opening_exchange import configure,inventory,menu,opportunity
from simulator import Action


class OpeningExchangeTests(unittest.TestCase):
    def test_two_opposite_one_way_matches_are_not_a_bilateral_trade(self):
        own=((5,0,0,0,0),(0,0,0,5,0))
        wants_wood=((0,0,5,0,0),(5,0,0,0,0))
        offers_wheat=((0,0,0,5,0),(0,0,5,0,0))
        self.assertEqual(opportunity(own,[wants_wood,offers_wheat],"paired"),0)
        self.assertEqual(opportunity(own,[wants_wood,offers_wheat],"pooled"),5)
        swap=((0,0,0,3,0),(2,0,0,0,0))
        self.assertEqual(opportunity(own,[swap],"paired"),2)

    def test_port_reduces_its_owner_barter_surplus_not_need(self):
        half=((7,0,0,2,2),(),())
        split=(half,half, (half[0],(),(0,)),(half[0],(),(None,)))
        regular,need=inventory(split,(0,1))
        better,need2=inventory(split,(0,2))
        generic,need3=inventory(split,(0,3))
        self.assertGreater(regular[0],generic[0])
        self.assertGreater(generic[0],better[0])
        self.assertEqual(need,need2)
        self.assertEqual(need,need3)
        self.assertAlmostEqual(regular[0]*.38,better[0])

    def test_not_main_first_setup_or_setup_road(self):
        bot=SimpleNamespace(lookahead=SimpleNamespace(forecast=1))
        a=Action("settlement",(0,))
        for phase,own,move in (("main",((0,1),),a),("setup_settlement",(),a),
              ("setup_road",((0,1),),Action("road",(0,)))):
            v=SimpleNamespace(phase=phase,buildings=own,seat=0)
            self.assertEqual(menu(bot,v,move,"paired"),())

    def test_checkpoint(self):
        self.assertEqual(configure({"mode":"paired","weight":.6}),("paired",.6))
        for w in (True,float("nan"),float("inf"),-1,2.1):
            with self.assertRaises(ValueError):
                configure({"mode":"paired","weight":w})
        with self.assertRaises(ValueError):
            configure({"mode":"perfect","weight":1.})

if __name__=="__main__":unittest.main()
