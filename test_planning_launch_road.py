import unittest

from planning_cards import Cards
from planning_launch_road import LaunchRoad, LaunchRoadBot, forecast_board, read_launch
from planning_snake import Snake
from planning_snake_cards import SnakeCardBot
from planning_v2 import PlanningParameters
from run import Bot, simulate
from simulator import Game
from board import NEIGHBORS


class LaunchRoadTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15))

    def bot(self,forecast=4):
        return LaunchRoadBot(*self.base,LaunchRoad(forecast,1,1,1,1,1.5))

    def test_projected_settlements_respect_each_other(self):
        g=Game(42)
        g.step(g.legal_actions()[0])
        v=g.view()
        forecasts=forecast_board(v.board,v.buildings,v.seat)
        self.assertEqual(len(forecasts),3)
        for future, launch in forecasts:
            self.assertEqual(sum(x is not None for x in future),8)
            self.assertEqual([future.count((s,1)) for s in range(4)],[2]*4)
            self.assertTrue(0<sum(launch)<=3)
            self.assertTrue(all(future[n] is None for i,b in enumerate(future) if b for n in NEIGHBORS[i]))

    def test_changes_some_road_choices_but_keeps_them_legal(self):
        changed=0
        for seed in range(48):
            g=Game(seed)
            cities=g.legal_actions()
            g.step(cities[seed%len(cities)])
            v=g.view()
            got=self.bot().choose(v)
            self.assertIn(got,v.actions)
            changed+=got!=SnakeCardBot(*self.base).choose(v)
        self.assertGreater(changed,0)

    def test_zero_forecast_matches_champion(self):
        def trace(bot):
            game,actions=simulate(40423,bots=[bot,*[Bot(83+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(self.bot(0)),trace(SnakeCardBot(*self.base)))

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            read_launch(dict(forecast=4,bottleneck=1,port=2,contest=float("nan"),optionality=0,floor=.5))
