from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from planning_equal_trade_wait import context, reach, settings, value
from simulator import Action,COSTS,Offer


class EqualTradeWaitTests(TestCase):
    def test_seven_can_remove_an_otherwise_complete_city_recipe(self):
        goals=((COSTS["city"],1.),)
        hand=(3,0,0,2,3)
        hist=(((0,0,0,0,0),30),)
        self.assertEqual(reach(hand,goals),1.)
        self.assertEqual(value(hand,goals,1,hist,False),1.)
        self.assertAlmostEqual(value(hand,goals,1,hist,True),.875)

    def test_never_replace_accept_that_immediately_enables_a_point(self):
        v=SimpleNamespace(phase="main",offer=Offer(0,1,(0,0,0,0,1),(1,0,0,0,0)),seat=1,scores=(3,4,3,2),
                          hand=(1,0,0,2,2),actions=(Action("accept"),Action("reject")),
                          buildings=(),roads=(),development_remaining=0)
        with (patch("planning_equal_trade_wait.active_seat",return_value=0),
              patch("planning_equal_trade_wait.position_build_objectives",return_value=(("city",5),))):
            self.assertIsNone(context(v,Action("accept"),False))
        with self.assertRaises(ValueError):
            settings({"mode":"unknown"})
