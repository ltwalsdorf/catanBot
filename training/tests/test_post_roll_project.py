import unittest
from types import SimpleNamespace
from simulator import Action, COSTS
from train_post_roll_project import retained, roll_receipt


class PostRollProjectTests(unittest.TestCase):
    def test_only_focal_normal_roll(self):
        view=SimpleNamespace(seat=2,phase="roll",turn=13,hand=(1,2,3,4,5))
        game=SimpleNamespace(phase="main",previous_roll=8)
        self.assertEqual(roll_receipt(game,view,Action("roll"),2),(13,view.hand,8))
        self.assertIsNone(roll_receipt(game,view,Action("roll"),3))
        self.assertIsNone(roll_receipt(game,view,Action("knight"),2))
        game.previous_roll=7
        self.assertIsNone(roll_receipt(game,view,Action("roll"),2))

    def test_city_funded_executed_or_lost(self):
        state=SimpleNamespace(hand=COSTS["city"],buildings=((2,1),))
        self.assertEqual(retained(state,2,Action("end"),("city",)),(1,))
        state.hand=(0,)*5
        self.assertEqual(retained(state,2,Action("city",(0,)),("city",)),(1,))
        self.assertEqual(retained(state,2,Action("buy"),("city",)),(0,))
