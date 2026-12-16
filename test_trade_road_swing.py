from unittest import TestCase
from unittest.mock import patch
from planning_trade_road_swing import probability,route_need,settings

class TradeRoadSwingTests(TestCase):
    def test_probability_both_paid_roads_and_payment_reveal(self):
        pay=(0,0,1,0,0);gain=(1,0,0,0,0)
        beliefs={(1,2,1,0,0):.5,(0,2,1,0,0):.25,(1,2,0,0,0):.25}
        self.assertAlmostEqual(probability(beliefs,pay,gain,2),2/3)
        self.assertAlmostEqual(probability(beliefs,pay,gain,1),1/3)
        self.assertEqual(probability(beliefs,pay,gain,0),0.)

    def test_double_extension_requires_legal_path(self):
        old=(0,0,0,None,None)
        def length(b,rs,s):
            return rs.count(0) if s==0 else 0
        def sites(b,rs,s):
            if rs[3] is None:return [3]
            if rs[4] is None:return [4]
            return []
        route_need.cache_clear()
        with patch("planning_trade_road_swing.longest_road",length),patch("planning_trade_road_swing.available_road_sites",sites):
            self.assertEqual(route_need((),old,0,None),2)
            self.assertEqual(route_need((),old,0,0),0)
        route_need.cache_clear()

    def test_unsupported_and_invalid(self):
        self.assertEqual(settings({"geometry":True,"cut":.30}),(True,.30))
        for c in (None,{"geometry":0,"cut":.3},{"geometry":True,"cut":.0}):
            with self.assertRaises(ValueError):
                settings(c)
