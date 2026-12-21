import unittest
from random import Random
from types import SimpleNamespace

from board import Board, EDGES, POINTS
from census_payable_family_proposals import diverse, family_mask, jobs
from planning_certified_finish import State
from simulator import Action


class PayableFamilyProposalsTests(unittest.TestCase):
    def test_diverse_requires_a_distinct_family_not_just_a_different_move(self):
        a = Action("buy")
        b = Action("road",(1,))
        c = Action("bank",(1,2))
        d = Action("road",(2,))
        natural = (a, {"bank"}, 4, 9)
        score = (b, {"road"}, 4, 8)
        duplicate = (d, {"city"}, 4, 7)
        no_new = (c, {"bank","road"}, 4, 6)
        new = (c, {"bank","settlement"}, 4, 6)
        self.assertIsNone(diverse([score,duplicate,no_new],natural,score))
        self.assertEqual(diverse([score,duplicate,new],natural,score),new)

    def test_pay_then_count_development_inventory(self):
        board = Board.generate(Random(4))
        costs = (0,0,2,2,2)
        root = State((None,)*len(POINTS),(None,)*len(EDGES),costs,(19,)*5,4,None)
        for remaining in (1,2):
            v = SimpleNamespace(seat=0,board=board,development_remaining=remaining)
            self.assertEqual("buy" in family_mask(v,root,Action("buy"))[0], remaining==2)

    def test_disjoint_boards_balanced_seats_orders_and_markets(self):
        a,b = jobs("discovery"),jobs("replication")
        self.assertEqual(len(a),60*4*2)
        self.assertFalse({x[0] for x in a}&{x[0] for x in b})
        self.assertEqual({sum(k[1:]==(o,s,m) for k in a)
                          for o in range(6) for s in range(4) for m in (False,True)},{10})
