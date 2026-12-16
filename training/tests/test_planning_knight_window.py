import unittest
from dataclasses import replace

from board import TILES
from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_knight_window import KnightWindow,KnightWindowBot,read_knight
from planning_monopoly import Monopoly,MonopolyBot
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,Event,Game


class KnightWindowTest(unittest.TestCase):
    def setUp(self):
        self.common=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),
                     Counteroffer(2,.3,.1,0),Monopoly(1.45,.83,.15,3.9,1.62))

    def test_unblocking_own_production_before_dice(self):
        g=Game(27)
        g.turn=12
        g.phase="roll"
        tile=next(i for i,n in enumerate(g.board.numbers) if n in (6,8))
        g.robber=tile
        g.buildings[TILES[tile][0]]=(0,2)
        g.players[0].development=[("knight",1)]
        bot=KnightWindowBot(*self.common,KnightWindow(2,1,1,1,1))
        self.assertEqual(bot.choose(g.view()),Action("knight"))
        g.robber=next(i for i,n in enumerate(g.board.numbers) if not n)
        self.assertEqual(bot.choose(g.view()),Action("roll"))

    def test_no_changes_to_dice_robber_phase_tracking(self):
        g=Game(32)
        v=g.view()
        bot=KnightWindowBot(*self.common,KnightWindow(1,1,1,1,1))
        bot.tracker=None
        bot.observe(replace(v,events=(Event("development",(0,"knight")),)))
        self.assertTrue(bot.from_knight)
        bot.observe(replace(v,events=(Event("robber",(0,3)),)))
        self.assertFalse(bot.from_knight)
        bot.observe(replace(v,events=(Event("development",(1,"knight")),)))
        self.assertFalse(bot.from_knight)

    def test_immediate_army_victory_still_chosen(self):
        g=Game(65)
        g.turn=14
        g.phase="roll"
        g.players[0].development=[("knight",2)]
        v=replace(g.view(),scores=(8,8,6,6),knights_played=(2,1,0,0))
        bot=KnightWindowBot(*self.common,KnightWindow(0,0,0,6,0))
        self.assertEqual(bot.choose(v),Action("knight"))

    def test_disabled_preserves_full_game(self):
        def trace(b):
            g,actions=simulate(31089,bots=[b,*[Bot(53+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(g.winner)
            return actions
        self.assertEqual(trace(KnightWindowBot(*self.common,KnightWindow(0,0,0,0,0))),trace(MonopolyBot(*self.common)))

    def test_bad_fields(self):
        with self.assertRaises(ValueError):
            read_knight(dict(unblock=.2,pressure=1,race=1,preserve=.5,placement=float("inf")))
