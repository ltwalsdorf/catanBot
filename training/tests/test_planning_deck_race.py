import unittest
from collections import Counter
from dataclasses import replace

from planning_cards import Cards
from planning_deck_race import DeckRace, DeckRaceBot, reach_knights, unknown_deck, read_race
from planning_snake import Snake
from planning_snake_cards import SnakeCardBot
from planning_v2 import PlanningParameters
from run import Bot, simulate
from simulator import Game, Event, Action


class DeckRaceTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15))

    def test_without_replacement(self):
        self.assertAlmostEqual(reach_knights(5,2,2,1),.7)
        self.assertAlmostEqual(reach_knights(5,2,2,2),.1)
        self.assertEqual(reach_knights(5,2,5,3),0)

    def test_public_plays_and_own_cards_update_odds(self):
        g=Game(45)
        v=replace(g.view(), knights_played=(2,1,1,0),development=(("knight",0),("point",0),("plenty",0)))
        expected=unknown_deck(v,Counter({"roads":1,"plenty":1,"knight":4}))
        self.assertEqual(expected,{"knight":9,"roads":1,"plenty":0,"monopoly":2,"point":4})
        b=DeckRaceBot(*self.base,DeckRace(2,2,1,.4,2))
        b.observe(replace(v,events=(Event("development",(1,"roads")),)))
        self.assertEqual(b.used["roads"],1)
        self.assertEqual(b.used["point"],0)

    def test_zero_weights_match_incumbent_game(self):
        def trace(bot):
            game,actions=simulate(40471,bots=[bot,*[Bot(65+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(DeckRaceBot(*self.base,DeckRace(0,0,0,0,0))),trace(SnakeCardBot(*self.base)))

    def test_point_lottery_never_displaces_certain_win(self):
        g=Game(45)
        g.phase="main"
        g.buildings[0]=(0,1)
        g.players[0].cards=[0,0,1,2,3]
        v=replace(g.view(),scores=(9,8,7,6))
        b=DeckRaceBot(*self.base,DeckRace(4,6,0,3,2))
        self.assertIn(Action("buy"),v.actions)
        self.assertEqual(b.choose(v),Action("city",(0,)))

    def test_bad_parameter(self):
        with self.assertRaises(ValueError):
            read_race(dict(army=4,point=1,reserve=-1,utility=.6,horizon=1))

