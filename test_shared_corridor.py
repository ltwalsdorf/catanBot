from random import Random
import unittest

from board import EDGES,NEIGHBORS
from planning_shared_corridor import paths,portfolio,settings,union_cost
from simulator import Game


class SharedCorridorTest(unittest.TestCase):
    def test_shared_edges_are_paid_once(self):
        a=(0b011,0b10001); b=(0b110,)
        self.assertEqual(union_cost(a,b),3)
        self.assertEqual(union_cost((0b11,),(0b100,)),3)

    def test_joint_portfolio_rejects_adjacent_sites_and_respects_pieces(self):
        i=0
        j=next(x for x in range(1,54) if x not in NEIGHBORS[i])
        q=(1.,)*54
        menu=((i,(1,)),(j,(1,)))
        self.assertAlmostEqual(portfolio(menu,q,1,2,True),.62*(1+.53))
        self.assertEqual(portfolio(menu,q,1,2,False),.62)
        self.assertEqual(portfolio(menu,q,1,1,True),.62)
        adjacent=((i,(1,)),(NEIGHBORS[i][0],(1,)))
        self.assertEqual(portfolio(adjacent,q,1,2,True),.62)

    def test_paths_never_exceed_piece_supply_or_use_opponent_edges(self):
        g=Game(13)
        rng=Random(43)
        for _ in range(16):
            g.step(rng.choice(g.legal_actions()))
        b,r=tuple(g.buildings),tuple(g.roads)
        for p in range(4):
            for _,es in paths(b,r,p):
                for e in es:
                    self.assertLessEqual(e.bit_count(), min(2,15-r.count(p)))
                    self.assertTrue(all(r[j] is None for j in range(len(EDGES)) if e&(1<<j)))

    def test_validation(self):
        with self.assertRaises(ValueError):
            settings({"shared":0,"weight":2})
