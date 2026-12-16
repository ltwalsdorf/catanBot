import unittest
from random import Random

from board import Board,EDGES,POINTS,NEIGHBORS
from planning_certified_finish import State
from planning_plenty_double_build import evaluate,pair_ok,settings
from simulator import Action


class PlentyDoubleBuildTests(unittest.TestCase):
    def test_same_cards_cannot_buy_two_city_upgrades(self):
        b=[None]*len(POINTS)
        b[0]=b[20]=(0,1)
        state=State(tuple(b),(None,)*len(EDGES),(0,0,0,2,3),(12,)*5,2,None)
        board=Board.generate(Random(24))
        self.assertAlmostEqual(evaluate(state,0,board,True),1.)
        self.assertAlmostEqual(evaluate(state,0,board,False),1.67)
        funded=State(state.buildings,state.roads,(0,0,0,4,6),state.bank,2,None)
        self.assertGreaterEqual(evaluate(funded,0,board,True),1.67)

    def test_no_duplicate_vertices_or_adjacent_new_settlements(self):
        self.assertFalse(pair_ok(Action("city",(0,)),Action("city",(0,))))
        self.assertFalse(pair_ok(Action("settlement",(0,)),Action("settlement",(NEIGHBORS[0][0],))))
        self.assertTrue(pair_ok(Action("city",(0,)),Action("city",(1,))))

    def test_settings(self):
        self.assertEqual(settings({"shared":True,"weight":10}),(True,10))
        with self.assertRaises(ValueError):settings({"shared":True,"weight":float("inf")})
