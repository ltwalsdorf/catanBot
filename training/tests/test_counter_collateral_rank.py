import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action,Offer,bundle
from train_counter_collateral_rank import capture,gaps,move_cards


class CollateralTests(unittest.TestCase):
    def test_counter_changes_only_card_paid(self):
        q=Offer(0,1,bundle([3]),bundle([0]))
        v=SimpleNamespace(phase="main",offer=q,seat=1,turn=12,scores=(5,5,5,5),
                           actions=(Action("reject"),Action("accept"),Action("counter")),
                           hand=(1,1,1,0,2),hand_sizes=(5,5,5,5),
                           board=None,buildings=(),robber=0)
        with patch("train_counter_collateral_rank.site_counts",return_value=(0,1)),\
             patch("train_counter_collateral_rank.production",return_value=((0,)*5,)*4):
            m=capture(None,v,Action("accept"),1,12)
        self.assertEqual(m["actions"][1],["counter",[0,list(bundle([4])),list(q.give)]])
        self.assertEqual(m["actions"][0],["accept",[]])

    def test_receipt_alone_does_not_complete_a_road_cut_settlement(self):
        h=(1,1,1,0,2)
        self.assertEqual(gaps(move_cards(h,4,3),(0,0)),[9,9])
        self.assertEqual(gaps(move_cards(h,4,3),(0,1)),[9,0])
