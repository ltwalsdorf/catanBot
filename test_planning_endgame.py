import unittest
from dataclasses import replace

from planning_endgame import EndgameBot, FEATURES, eligible, features, parse_value
from planning_snake_cards import SnakeCardBot
from planning_snake import Snake
from planning_cards import Cards
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,COSTS,Game


class EndgameTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15))

    def test_eligible_observation_and_features(self):
        g=Game(5)
        g.phase="main"
        g.buildings[5]=(0,1)
        g.players[0].cards=[4,0,1,2,3]
        v=replace(g.view(),scores=(8,7,6,6))
        b=EndgameBot(*self.base,((.02,)*len(FEATURES),18,8))
        self.assertTrue(eligible(v,8))
        self.assertFalse(eligible(v,9))
        for a in v.actions:
            x=features(b,v,a)
            self.assertEqual(len(x),len(FEATURES))
        self.assertNotEqual(features(b,v,Action("end")),features(b,v,Action("buy")))
        self.assertIn(b.choose(v),v.actions)

    def test_direct_win_never_displaced(self):
        g=Game(9)
        g.phase="main"
        g.buildings[4]=(0,1)
        g.players[0].cards=list(COSTS["city"])
        v=replace(g.view(),scores=(9,8,7,6))
        b=EndgameBot(*self.base,((5.,)*len(FEATURES),60,6))
        self.assertEqual(b.choose(v),Action("city",(4,)))

    def test_zero_stays_identical(self):
        def trace(bot):
            game,actions=simulate(61383,bots=[bot,*[Bot(171+r) for r in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(EndgameBot(*self.base,((1.,)*len(FEATURES),0,6))),trace(SnakeCardBot(*self.base)))

    def test_schema_validation(self):
        with self.assertRaises(ValueError):
            parse_value({"weights":[0.]*len(FEATURES),"scale":9,"minimum":3})
