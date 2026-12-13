import unittest
from copy import deepcopy
from board import EDGES,NEIGHBORS
from planning_point_route import lines
from simulator import Game,Action

def fixture(cards):
    g=Game(25)
    g.buildings[0]=(0,1)
    g.phase="main"
    g.players[0].cards[:]=cards
    g.bank[:]=[19-x for x in cards]
    return g

class PointRouteTests(unittest.TestCase):
    def test_two_conversions_real_engine_and_public_supply_limit(self):
        g=fixture([8,0,0,2,1])
        self.assertFalse(lines(g.view(),2,use_road=False))
        paths=lines(g.view(),3,use_road=False)
        self.assertTrue(paths)
        for path,_ in paths:
            self.assertEqual(tuple(a.kind for a in path),("bank","bank","city"))
            m=deepcopy(g);rng=m.rng.getstate()
            for a in path:m.step(a);m.check_invariants()
            self.assertEqual(m.score(0),g.score(0)+1)
            self.assertEqual(m.rng.getstate(),rng)
        g.players[1].cards[4]=17;g.bank[4]=1
        self.assertFalse(lines(g.view(),3,use_road=False))

    def test_new_road_can_create_legal_settlement_path(self):
        g=fixture([2,2,1,1,0])
        end=NEIGHBORS[0][0]
        g.roads[EDGES.index(tuple(sorted((0,end))))]=0
        options=lines(g.view(),2,use_bank=False)
        self.assertTrue(options)
        for path,_ in options:
            p=deepcopy(g)
            self.assertEqual(tuple(x.kind for x in path),("road","settlement"))
            for a in path:p.step(a);p.check_invariants()
            self.assertGreater(p.score(0),g.score(0))
