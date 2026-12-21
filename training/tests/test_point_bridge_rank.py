import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_point_bridge_rank import frontiers


class PointBridgeRankTests(unittest.TestCase):
    def test_structural_only_frontier_requires_executable_chain(self):
        root=SimpleNamespace(road_holder=1, points=4)
        a=SimpleNamespace(road_holder=1, points=4)
        b=SimpleNamespace(road_holder=1, points=5)
        c=SimpleNamespace(road_holder=1, points=6)
        v=SimpleNamespace(seat=0,board=None)
        moves=[Action("bank",(0,1)),Action("city",(2,)),Action("settlement",(3,))]
        with patch("train_point_bridge_rank.advance",side_effect=[a,b,c]) as draw, \
             patch("train_point_bridge_rank.point_moves",side_effect=[[moves[1]],[moves[2]]]), \
             patch("train_point_bridge_rank.quality",side_effect=lambda v,n,r:(n.points-r.points,0,0)):
            self.assertEqual(frontiers(v,root,moves[0]),((1,0,0),(2,0,0)))
        self.assertEqual([x.args[-1] for x in draw.call_args_list],moves)

    def test_award_changes_are_not_valued_as_structural_points(self):
        root=SimpleNamespace(road_holder=None, points=4)
        node=SimpleNamespace(road_holder=0, points=4)
        v=SimpleNamespace(seat=0,board=None)
        with patch("train_point_bridge_rank.advance",return_value=node), \
             patch("train_point_bridge_rank.point_moves") as further:
            self.assertIsNone(frontiers(v,root,Action("road",(5,))))
            further.assert_not_called()
