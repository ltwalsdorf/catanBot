import unittest
from dataclasses import replace

from planning_cards import Cards
from planning_conversion import Conversion, ConversionBot, finish_paths, read_conversion
from planning_snake import Snake
from planning_snake_cards import SnakeCardBot
from planning_v2 import PlanningParameters
from simulator import Action, COSTS, Game


class ConversionTest(unittest.TestCase):
    def test_two_port_exchanges_finish_city(self):
        hand=(4,0,0,2,1)
        cost=COSTS["city"]
        self.assertFalse(finish_paths(hand,(10,)*5,(2,4,4,4,4),cost,1,False,10))
        rows=finish_paths(hand,(10,)*5,(2,4,4,4,4),cost,2,False,10)
        self.assertIn((2,2,(Action("bank",(0,4)),)*2),rows)
        self.assertFalse(finish_paths(hand,(10,10,10,10,1),(2,4,4,4,4),cost,2,False,10))

    def test_plenty_can_unlock_an_exchange(self):
        hand=(3,0,0,1,2)
        rows=finish_paths(hand,(10,10,10,10,1),(4,)*5,COSTS["city"],1,True,10)
        self.assertIn((3,2,(Action("plenty",(1,0,0,1,0)),Action("bank",(0,4)))),rows)

    def test_no_illegal_card_or_site(self):
        g=Game(10)
        g.phase="main"
        g.players[0].cards=[8,0,0,2,1]
        bot=ConversionBot(5,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),
                          Cards(0,1,0),Conversion(9,2,0,1))
        v=replace(g.view(),scores=(9,7,6,6))
        parent=SnakeCardBot(5,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,1,0))
        self.assertEqual(bot.choose(v),parent.choose(v))
        g.buildings[0]=(0,1)
        v=replace(g.view(),scores=(9,7,6,6))
        self.assertEqual(bot.choose(v),Action("bank",(0,4)))
        g.step(Action("bank",(0,4)))
        self.assertEqual(bot.choose(replace(g.view(),scores=(9,7,6,6))),Action("bank",(0,4)))
        g.step(Action("bank",(0,4)))
        self.assertEqual(bot.choose(replace(g.view(),scores=(9,7,6,6))),Action("city",(0,)))

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            read_conversion(dict(min_vp=4,max_swaps=3,max_spend=3,plenty_cost=1))
