from dataclasses import replace
from unittest import TestCase

from planning_road_port_option import investment,new_sites,settings
from simulator import Action,Game

class RoadPortOptionTest(TestCase):
    def test_funded_new_port_weakly_increases_same_sites_financing(self):
        v=replace(Game(30423).view(),hand=(2,2,1,2,3),bank=(12,12,12,12,12))
        i,_,_=v.board.ports[0]
        a=investment(v,i,False,(4,)*5)
        b=investment(v,i,True,(4,)*5)
        self.assertEqual(a[0],1.)
        self.assertEqual(a[0],b[0])
        self.assertGreaterEqual(b[1],a[1])
        self.assertLess(min(b[2]),4)

    def test_exclude_site_already_reached(self):
        from board import EDGES
        v=Game(2).view()
        self.assertTrue(new_sites(v,Action("road",(0,))))
        v=replace(v,roads=(v.seat,)+v.roads[1:])
        self.assertEqual(new_sites(v,Action("road",(0,))),[])

    def test_settings(self):
        self.assertEqual(settings({"unlock":False,"weight":0}),(False,0))
        for x in ({},{"unlock":1,"weight":3},{"unlock":True,"weight":float("nan")}):
            with self.assertRaises(ValueError):settings(x)
