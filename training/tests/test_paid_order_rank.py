import unittest
from types import SimpleNamespace

from board import EDGES, POINTS
from planning_certified_finish import State
from simulator import Action
from train_paid_order_rank import follow, match_budget


class PaidOrderRankTests(unittest.TestCase):
    def test_followup_checks_remaining_deck_after_current_purchase(self):
        node=State((None,)*len(POINTS),(None,)*len(EDGES),(0,0,1,1,1),(19,)*5,3,None)
        v=SimpleNamespace(seat=0,board=SimpleNamespace(ports=()),development_remaining=1)
        self.assertNotIn(Action("buy"),follow(v,node,Action("buy")))
        self.assertIn(Action("buy"),follow(v,node,Action("bank",(0,1))))

    def test_followup_bank_requires_both_spare_stock_and_payment(self):
        node=State((None,)*len(POINTS),(None,)*len(EDGES),(4,0,0,0,0),(15,0,1,0,0),3,None)
        v=SimpleNamespace(seat=0,board=SimpleNamespace(ports=()),development_remaining=0)
        self.assertEqual(follow(v,node,Action("buy")),{Action("bank",(0,2))})

    def test_edit_budget_matches_both_orders_in_same_paid_pair(self):
        ps=[{"actions":[[a,[]],[b,[]]]} for a,b in (("road","buy"),("buy","road"),("bank","buy"))]
        self.assertEqual(match_budget(ps,[0.,1.,9.],{0}),{1})
