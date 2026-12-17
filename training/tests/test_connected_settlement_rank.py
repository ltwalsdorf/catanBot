"""Score discounts against existing production, not a nominal port label."""
import unittest
from random import Random
from types import SimpleNamespace
import training
from board import Board,TILES,EDGES,POINTS
from planning_certified_finish import initial
from simulator import Action
from train_connected_settlement_rank import eligible,pay,signature


class ConnectedSettlementTests(unittest.TestCase):
    def test_generic_port_is_measured_after_construction(self):
        gen=Board.generate(Random(317))
        x,y=next((x,y) for x,y,k in gen.ports if k is None)
        tile=next(i for i,c in enumerate(TILES) if gen.numbers[i] and any(v not in (x,y) for v in c))
        b=[None]*len(POINTS)
        b[next(v for v in TILES[tile] if v not in (x,y))]=(0,1)
        v=SimpleNamespace(board=gen,buildings=tuple(b),roads=(None,)*len(EDGES),seat=0,
            hand=(1,1,1,1,0),bank=(10,)*5,scores=(3,2,2,2),road_award=None,
            robber=next(i for i,n in enumerate(gen.numbers) if not n))
        start=initial(v)
        self.assertEqual(signature(v,start,x)[0][0],0)
        self.assertGreater(signature(v,pay(v,start,Action("settlement",(x,))),x)[0][0],0)

    def test_danger_and_active_trade_are_excluded(self):
        a=Action("settlement",(3,))
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=(4,9,2,2),actions=(a,))
        self.assertFalse(eligible(v,a))
        v.scores=(4,3,2,2)
        self.assertTrue(eligible(v,a))
        v.offer=object()
        self.assertFalse(eligible(v,a))


if __name__=="__main__":
    unittest.main()
