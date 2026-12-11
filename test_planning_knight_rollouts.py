from dataclasses import replace
import unittest

from board import TILES
from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_knight_rollouts import FEATURES,KnightRolloutBot,features,read_knight_fit
from planning_monopoly import Monopoly,MonopolyBot
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,Game


class KnightRolloutsTest(unittest.TestCase):
    def setUp(self):
        self.args=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,0),
                   Counteroffer(2,.3,.1,0),Monopoly(.5,.5,.5,2,2))

    def learned(self,bias,cut=0):
        return KnightRolloutBot(*self.args,read_knight_fit({"weights":[bias]+[0.]*(len(FEATURES)-1),"cut":cut}))

    def test_hold_or_play_from_same_state(self):
        g=Game(58)
        g.phase="roll"
        g.turn=12
        g.players[0].development=[("knight",1)]
        self.assertEqual(self.learned(-1).choose(g.view()),Action("roll"))
        self.assertEqual(self.learned(1).choose(g.view()),Action("knight"))

    def test_cannot_hold_when_knight_wins_game(self):
        g=Game(59)
        g.phase="roll"
        g.turn=12
        g.players[0].development=[("knight",1)]
        g.players[0].knights=2
        v=replace(g.view(),scores=(8,7,6,5))
        self.assertEqual(self.learned(-1).choose(v),Action("knight"))

    def test_blocked_resource_distinguishes_pre_roll_from_main(self):
        g=Game(63)
        tile=next(i for i,n in enumerate(g.board.numbers) if n)
        g.robber=tile
        g.buildings[TILES[tile][0]]=(0,1)
        g.phase="roll"
        v=g.view()
        before=dict(zip(FEATURES,features(v)))
        after=dict(zip(FEATURES,features(replace(v,phase="main"))))
        self.assertGreater(before["roll_unblock"],0)
        self.assertEqual(after["roll_unblock"],0)
        self.assertEqual(before["own_blocked"],after["own_blocked"])

    def test_zero_weights_and_cut_match_incumbent(self):
        def trace(b):
            g,actions=simulate(58012,bots=[b,*[Bot(19+i) for i in range(3)]],resource_observers=True)
            self.assertIsNotNone(g.winner)
            return actions
        self.assertEqual(trace(self.learned(0)),trace(MonopolyBot(*self.args)))

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            read_knight_fit({"weights":[float("nan")]*len(FEATURES),"cut":0})
