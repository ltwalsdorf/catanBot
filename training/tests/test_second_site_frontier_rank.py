import unittest

from board import EDGES, POINTS
from train_second_site_frontier_rank import jobs, open_paths


class SecondSiteFrontierRankTests(unittest.TestCase):
    def test_actual_occupied_edge_blocks_frontier(self):
        roads=[None]*len(EDGES)
        b=[None]*len(POINTS)
        self.assertEqual(open_paths(b,roads,0,0),[])
        roads[0]=0
        b[EDGES[0][0]]=(0,1)
        q=open_paths(b,roads,0,0)
        self.assertTrue(q)
        j,e=q[0]
        roads[e]=2
        self.assertNotIn((j,e),open_paths(b,roads,0,0))
        roads[e]=None
        b[j]=(3,1)
        self.assertNotIn((j,e),open_paths(b,roads,0,0))

    def test_fresh_disjoint_board_sets_and_all_orders(self):
        fit,hold=jobs("fit"),jobs("hold")
        self.assertFalse({x[0] for x in fit}&{x[0] for x in hold})
        for f in (fit,hold):
            self.assertEqual({o for _,o,_,_ in f},set(range(6)))
            self.assertEqual(len(f),84*4*2)
