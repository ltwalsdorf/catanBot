import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_competing_project_rank import targets,train


class CompetingProjectTests(unittest.TestCase):
    def test_each_target_is_exact_and_geometry_legal(self):
        v=SimpleNamespace(seat=0,buildings=((0,1),(0,1),None,(1,1)),roads=())
        bot=SimpleNamespace(score=lambda v,m:m.args[0])
        with patch("train_competing_project_rank.access",return_value=[2]):
            self.assertEqual(targets(bot,v),(Action("city",(1,)),Action("settlement",(2,))))
        with patch("train_competing_project_rank.access",return_value=[]):
            self.assertIsNone(targets(bot,v))

    def test_dense_project_learning_retains_terminal_control(self):
        p=dict(actions=[dict(x=[0]),dict(x=[1]),dict(x=[-1])],
               rollouts=[[[0,4,0],[0,4,1],[0,4,2]]]*2)
        model=train([dict(position=p,strict=b) for b in (False,True)])
        self.assertEqual(model["terminal"]["weights"],[0.])
        self.assertGreater(model["city"]["weights"][0],0)
        self.assertLess(model["settlement"]["weights"][0],0)
