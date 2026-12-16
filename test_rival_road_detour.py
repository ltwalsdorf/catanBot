import unittest

from planning_rival_road_detour import portfolio,settings


class RivalRoadDetourTests(unittest.TestCase):
    def test_equally_short_detour_avoids_false_denial(self):
        rows=((0,(1<<2,1<<5)),)
        self.assertAlmostEqual(portfolio(rows,(1.,)),.66)
        self.assertAlmostEqual(portfolio(rows,(1.,),2,False),0.)
        self.assertAlmostEqual(portfolio(rows,(1.,),2,True),.66)

    def test_extra_edge_only_partly_denies(self):
        rows=((0,(1<<2,(1<<5)|(1<<6))),)
        self.assertAlmostEqual(portfolio(rows,(1.,),2,True),.43)
        self.assertAlmostEqual(portfolio(rows,(1.,),5,True),.66)

    def test_own_reached_or_completely_cut(self):
        rows=((0,(0,)),(1,(1<<4,)))
        self.assertAlmostEqual(portfolio(rows,(1.,1.),4,True),1.)
        self.assertEqual(portfolio(((1,(1<<4,)),),(1.,1.),4,True),0.)

    def test_settings(self):
        self.assertEqual(settings({"detour":True,"weight":10}),(True,10))
        with self.assertRaises(ValueError):settings({"detour":False,"weight":float("inf")})
