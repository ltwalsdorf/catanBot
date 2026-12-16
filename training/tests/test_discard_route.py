from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_discard_route import combined, menu, progress, settings

class DiscardRouteTests(TestCase):
    def test_geometry_distinguishes_deeper_and_blocked(self):
        v=SimpleNamespace(buildings=((0,1),None),roads=(0,None),seat=0,development_remaining=0)
        with patch("planning_discard_route.position_build_objectives",return_value=(("settlement",1.2),("road",.9))):
            with patch("planning_discard_route.reachable",return_value=()):
                self.assertEqual(menu(v,True)[1],())
                self.assertEqual(menu(v,False)[1][0][0],combined("road","settlement"))
            with patch("planning_discard_route.reachable",return_value=((20,2),)):
                self.assertEqual(menu(v,True)[1][0][0],combined("road","road","settlement"))

    def test_maritime_requires_surplus_and_stock(self):
        c=(1,1,1,1,0);rates=(4,)*5;hand=(1,1,1,0,4)
        self.assertEqual(progress(hand,c,(1,)*5,rates,True),.78)
        self.assertLess(progress(hand,c,(1,1,1,0,1),rates,True),.78)
        self.assertLess(progress((1,1,1,0,3),c,(1,)*5,rates,True),.78)

    def test_geometry_flag_and_weight_validation(self):
        self.assertEqual(settings({"geometry":True,"weight":2.5}),(True,2.5))
        for bad in ({"geometry":0,"weight":2.5},{"geometry":True,"weight":float("inf")},{"geometry":True,"weight":4.1}):
            with self.assertRaises(ValueError):
                settings(bad)
