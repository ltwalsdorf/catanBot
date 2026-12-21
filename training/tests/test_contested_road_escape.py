"""Public denial footprint agrees with explicit legal topology afterstates."""
import unittest

from board import EDGES, INCIDENT, POINTS
from census_contested_road_escape import footprint, threats
from planning_economy_beam import access
from simulator import available_road_sites


class ContestedRoadEscapeTests(unittest.TestCase):
    def test_one_road_shadow_matches_brute_force(self):
        buildings=[None]*len(POINTS)
        roads=[None]*len(EDGES)
        a,a_tip=EDGES[0]
        b,_=EDGES[len(EDGES)//2]
        buildings[a]=(1,1)
        buildings[b]=(2,1)
        roads[0]=1
        roads[next(e for e in INCIDENT[a_tip] if e != 0)]=1
        roads[len(EDGES)//2]=2
        direct,via=threats(tuple(buildings),tuple(roads),0)
        raw={x for j in (1,2,3) for x in access(tuple(buildings),tuple(roads),j)}
        self.assertTrue(raw)
        expanded=set(raw)
        for j in (1,2,3):
            for e in available_road_sites(buildings,roads,j):
                r=roads.copy()
                r[e]=j
                expanded.update(access(tuple(buildings),tuple(r),j))
        self.assertEqual(direct,footprint(raw))
        self.assertEqual(via,footprint(expanded))
        self.assertGreater(len(via),len(direct))

    def test_focal_roads_are_not_rival_denial(self):
        buildings=(None,)*len(POINTS)
        roads=(0,)+(None,)*(len(EDGES)-1)
        self.assertEqual(threats(buildings,roads,0),(set(),set()))
