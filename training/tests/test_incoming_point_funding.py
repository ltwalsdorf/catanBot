from types import SimpleNamespace
import unittest

from board import EDGES, POINTS
from simulator import COSTS
from train_incoming_point_funding import missing, site_counts


class IncomingPointFundingTests(unittest.TestCase):
    def test_site_requires_focal_road_or_own_settlement(self):
        buildings, roads = [None]*len(POINTS), [None]*len(EDGES)
        v = SimpleNamespace(seat=0,buildings=buildings,roads=roads)
        self.assertEqual(site_counts(v),(0,0))
        site,other = EDGES[0]
        roads[0] = 1
        self.assertEqual(site_counts(v),(0,0))
        roads[0] = 0
        self.assertEqual(site_counts(v),(0,2))
        buildings[site] = (0,1)
        self.assertEqual(site_counts(v),(1,0))
        buildings[site] = (1,1)
        self.assertEqual(site_counts(v),(0,0))

    def test_recipe_counts_exact_shortfall(self):
        self.assertEqual(missing((12,0,0,1,3),COSTS["city"]),1)
        self.assertEqual(missing((0,0,0,2,3),COSTS["city"]),0)
        self.assertEqual(missing((0,0,0,0,20),COSTS["settlement"]),4)
