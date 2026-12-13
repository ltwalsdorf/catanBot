import unittest

from planning_adaptive_draft import AdaptiveDraft,AdaptiveDraftBot,draft,evidence,joint_scenarios,rankings,read_adaptive
from planning_snake import board_features
from planning_cards import Cards
from planning_snake import ALL, BLOCK, Snake
from planning_snake_cards import SnakeCardBot
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Game


class AdaptiveDraftTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15))

    def test_update_uses_legal_sites_and_favors_matching_style(self):
        tested=False
        for seed in range(50):
            profiles=board_features(Game(seed).board)
            v=rankings(profiles,None,4)[0]
            if v==rankings(profiles,None,0)[0]:
                continue
            vals=evidence(profiles,((0,v),))
            self.assertGreater(vals[0][4],vals[0][0])
            self.assertTrue(all(x==0 for x in vals[1]))
            self.assertEqual(len(joint_scenarios(vals,1,2)),3)
            tested=True
            break
        self.assertTrue(tested)

    def test_forecast_blocks_neighbor_vertices(self):
        f=board_features(Game(85).board)
        v=rankings(f,None,1)[0]
        self.assertEqual(draft(f,ALL,[None]*4,(1,),(0,1,2,3)),ALL&~BLOCK[v])

    def test_zero_weights_match_incumbent(self):
        def trace(bot):
            game,actions=simulate(12381,bots=[bot,*[Bot(182+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        bot=AdaptiveDraftBot(*self.base,AdaptiveDraft(0,1,1,1,.5))
        self.assertEqual(trace(bot),trace(SnakeCardBot(*self.base)))
        self.assertEqual(len(bot.history),8)

    def test_handles_nonfinite_parameters(self):
        with self.assertRaises(ValueError):
            read_adaptive(dict(forecast=1,evidence=2,robustness=2,expansion=1,portfolio=float("inf")))
