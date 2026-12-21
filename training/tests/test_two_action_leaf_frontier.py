from types import SimpleNamespace
from unittest.mock import patch
import unittest

from simulator import Action
import train_two_action_leaf_frontier as job


class TwoActionLeafFrontierTest(unittest.TestCase):
    def test_end_has_no_second_same_turn_move(self):
        v=SimpleNamespace(seat=0)
        root=SimpleNamespace(road_holder=None)
        with patch.object(job,"score",return_value=5),patch.object(job,"leaf",return_value=(1.,2.,3.)), \
             patch.object(job,"steps",side_effect=AssertionError("End cannot plan a second move")):
            stats=job.portfolio(v,root,Action("end"))
        self.assertEqual((stats["frontier"],stats["regret"],stats["choice"]),((1.,2.,3.),0.,None))

    def test_best_independent_scores_are_not_claimed_as_a_joint_leaf(self):
        v=SimpleNamespace(seat=0,board=None)
        root=SimpleNamespace(road_holder=None,name="root")
        first=SimpleNamespace(road_holder=None,name="first")
        city=SimpleNamespace(road_holder=None,name="city")
        road=SimpleNamespace(road_holder=None,name="road")
        a,b=Action("city",(1,)),Action("road",(2,))
        values={"first":(1.,1.,1.),"city":(4.,1.,1.),"road":(1.,4.,1.)}
        with patch.object(job,"score",return_value=5),patch.object(job,"advance",side_effect=[first,city,road]), \
             patch.object(job,"steps",return_value=[a,b]),patch.object(job,"leaf",side_effect=lambda v,x:values[x.name]):
            stats=job.portfolio(v,root,Action("bank",(1,2)))
        self.assertEqual(stats["frontier"],(4.,4.,1.))
        self.assertEqual(stats["leaf"],(4.,1.,1.))
        self.assertEqual(stats["regret"],3.)
        self.assertEqual(stats["choice"],a)

    def test_immediate_road_award_change_excluded(self):
        v=SimpleNamespace(seat=0,board=None)
        with patch.object(job,"score",return_value=5), \
             patch.object(job,"advance",return_value=SimpleNamespace(road_holder=0)):
            self.assertIsNone(job.portfolio(v,SimpleNamespace(road_holder=1),Action("road",(3,))))
