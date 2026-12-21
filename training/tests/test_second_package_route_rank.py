import unittest

from board import EDGES, POINTS
from train_second_package_route_rank import features, frontier, jobs


class SecondPackageRouteRankTests(unittest.TestCase):
    def test_route_features_do_not_read_terminal_records(self):
        r=dict(position=dict(x=[1,2],route=[3]),final="not a feature",wins="neither is this")
        self.assertEqual(features(r,"basic"),[1,2])
        self.assertEqual(features(r,"route"),[1,2,3])

    def test_frontier_tracks_only_open_sites_reachable_from_own_road(self):
        b=[None]*len(POINTS)
        roads=[None]*len(EDGES)
        p=[([3,0,0,0,0],None,None)]*len(b)
        a,_=EDGES[0]
        b[a]=(0,1)
        self.assertEqual(frontier(b,roads,0,p),([],[0,0,0]))
        roads[0]=0
        sites,rate=frontier(b,roads,0,p)
        self.assertTrue(sites)
        self.assertEqual(rate[0],len(sites)/6)
        self.assertEqual(rate[2],0)
        b[sites[0]]=(1,1)
        self.assertNotIn(sites[0],frontier(b,roads,0,p)[0])

    def test_board_blocks_are_disjoint(self):
        self.assertFalse({q[0] for q in jobs("fit")}&{q[0] for q in jobs("hold")})
