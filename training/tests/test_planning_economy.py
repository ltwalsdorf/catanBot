import unittest
from dataclasses import replace

from board import TOUCHES
from planning_cards import Cards
from planning_economy import Economy, EconomyBot, economy, read_economy, time_to_build
from planning_snake import Snake
from planning_snake_cards import SnakeCardBot
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,COSTS,Game


class EconomyTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15))

    def test_port_value_not_double_spent(self):
        hand=(4,0,0,2,1)
        cost=COSTS["city"]
        self.assertEqual(time_to_build(hand,(.14,.03,.06,.09,.10),(2,4,4,4,4),cost),0)
        self.assertGreater(time_to_build(hand,(.14,.03,.06,.09,.10),(4,)*5,cost),0)

    def test_city_produces_twice_and_robber_temporarily_reduces_it(self):
        game=Game(75)
        s=next(v for v,ts in enumerate(TOUCHES) if all(game.board.numbers[t] for t in ts))
        values=[]
        for level in (1,2):
            game.buildings[s]=(0,level)
            normal,_,_=economy(game.board,tuple(game.buildings),game.robber,0)
            blocked,_,_=economy(game.board,tuple(game.buildings),TOUCHES[s][0],0)
            self.assertLess(sum(blocked),sum(normal))
            values.append(sum(normal))
        self.assertAlmostEqual(values[1],2*values[0])

    def test_late_direct_win_not_changed(self):
        g=Game(72)
        g.phase="main"
        g.buildings[0]=(0,1)
        g.players[0].cards=list(COSTS["city"])
        v=replace(g.view(),scores=(9,7,6,5))
        bot=EconomyBot(*self.base,Economy(4,4,4,4,4))
        self.assertEqual(bot.choose(v),Action("city",(0,)))

    def test_zero_economy_same_full_game(self):
        def trace(bot):
            game,actions=simulate(40453,bots=[bot,*[Bot(43+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(EconomyBot(*self.base,Economy(0,0,0,0,0))),trace(SnakeCardBot(*self.base)))

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            read_economy(dict(tempo=4,growth=1,variety=2,ports=float("nan"),city=.5))
