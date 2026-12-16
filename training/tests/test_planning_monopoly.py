import unittest
from dataclasses import replace

from planning_cards import Cards
from planning_counteroffer import Counteroffer, CounterofferBot
from planning_monopoly import Monopoly, MonopolyBot, read_monopoly, take_count
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,Game


class MonopolyTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),Counteroffer(2,.3,.1,0))

    def test_closing_move_uses_exact_resource_aggregate(self):
        g=Game(32)
        g.phase="main"
        g.turn=12
        g.players[0].development=[("monopoly",1)]
        g.buildings[4]=(0,1)
        g.players[0].cards=[0,0,0,2,1]
        g.players[1].cards=[6,0,0,0,2]
        g.bank=[13,19,19,17,16]
        before=replace(g.view(),scores=(9,8,7,6))
        b=MonopolyBot(*self.base,Monopoly(.5,.5,.5,2,2))
        self.assertEqual(take_count(before,4),2)
        self.assertEqual(b.choose(before),Action("monopoly",(4,)))
        g.step(Action("monopoly",(4,)))
        self.assertEqual(b.choose(replace(g.view(),scores=(9,8,7,6))),Action("city",(4,)))

    def test_patience_with_no_inventory(self):
        g=Game(15)
        g.turn=12
        g.phase="roll"
        g.players[0].development=[("monopoly",1)]
        self.assertEqual(MonopolyBot(*self.base,Monopoly(1,1,1,1,1)).choose(g.view()),Action("roll"))

    def test_zero_weights_preserve_play(self):
        def trace(bot):
            game,actions=simulate(28093,bots=[bot,*[Bot(19+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(MonopolyBot(*self.base,Monopoly(0,0,0,0,0))),trace(CounterofferBot(*self.base)))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            read_monopoly(dict(conversion=1,denial=1,surplus=1,patience=1,early=float("inf")))
