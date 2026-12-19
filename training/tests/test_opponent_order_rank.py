import unittest
from types import SimpleNamespace
from unittest.mock import patch

from train_opponent_order_rank import threats,vector


class OpponentOrderTests(unittest.TestCase):
    def test_sorted_control_is_invariant_but_order_arm_changes(self):
        x=dict(x=[1],threat=[[.4,2],[.7,1],[.6,3]])
        y=dict(x=x["x"],threat=list(reversed(x["threat"])))
        self.assertEqual(vector(x,"sorted"),vector(y,"sorted"))
        self.assertNotEqual(vector(x,"order"),vector(y,"order"))
        self.assertCountEqual(vector(x,"sorted"),vector(x,"order"))

    def test_relative_order_wraps_around(self):
        v=SimpleNamespace(seat=2,scores=[3,4,5,6],hand_sizes=[0]*4,development_sizes=[0]*4,
                          knights_played=[0]*4,board=None,buildings=(),robber=0)
        with patch("train_opponent_order_rank.production",return_value=[[0]]*4):
            self.assertEqual([x[0] for x in threats(v)],[.6,.3,.4])
