import unittest
from train_trade_discard_retention import exposure,retention
from simulator import COSTS


class DiscardRetentionTests(unittest.TestCase):
    def test_uniform_is_not_best_case(self):
        self.assertEqual(retention((1,7,0,0,0),(1,0,0,0,0)),(.5,1))

    def test_city_recipe_too_large_to_survive_four_cards(self):
        self.assertEqual(retention((1,1,1,2,3),COSTS["city"]),(0.,0))
        self.assertEqual(retention((0,0,0,2,3),COSTS["city"]),(1.,1))

    def test_support_excludes_unavailable_board_projects(self):
        _,signals=exposure((1,1,1,2,3),(False,False,False,False),.25)
        self.assertEqual(signals,[0.]*8)
        size,signals=exposure((1,1,1,2,3),(True,False,False,False),.25)
        self.assertEqual(size,[1,.125])
        self.assertEqual(signals[:2],[.25,.25])
