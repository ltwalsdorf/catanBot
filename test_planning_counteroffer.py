import unittest
from dataclasses import replace
from planning_cards import Cards
from planning_counteroffer import Counteroffer, CounterofferBot, change_in_finish, read_counter
from planning_snake import Snake
from planning_snake_cards import SnakeCardBot
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action, Event, Game, Offer, bundle


class TestCounteroffer(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15))

    def test_counter_validates_and_has_no_ping_pong(self):
        g=Game(75)
        g.phase="main"
        g.players[0].cards=[0,1,0,0,0]
        g.players[1].cards=[0,0,1,0,0]
        g.offer=Offer(1,0,bundle([2]),bundle([1,1]))
        bot=CounterofferBot(*self.base,Counteroffer(2,0,0,0))
        # Isolate the contract from heuristic ranking.
        bot.own_value=lambda *args: 1
        bot.rival_terms=lambda *args,**kw: (1,0)
        v=g.view()
        out=bot.choose(v)
        self.assertEqual(out,Action("counter",(1,bundle([1]),bundle([2]))))
        g.validate(out)
        bot.tracker=None
        bot.observe(replace(v,events=(Event("counter",(g.offer,)),)))
        self.assertEqual(bot.choose(v),Action("reject"))

    def test_not_gifting_an_immediate_win(self):
        g=Game(35)
        g.phase="main"
        g.players[0].cards=[0,0,0,0,1]
        g.players[1].cards=[0,0,1,2,2]
        g.buildings[0]=(1,1)
        o=Offer(1,0,bundle([2]),bundle([4]))
        g.offer=o
        b=CounterofferBot(*self.base,Counteroffer(0,3,0,0))
        b.own_value=lambda *args: 1
        b._trade_beliefs[1]={(0,0,1,2,2):1.0}
        v=replace(g.view(),scores=(7,9,6,6))
        self.assertEqual(b.choose(v),Action("reject"))
        self.assertTrue(change_in_finish((0,0,1,2,2),(0,0,0,2,3),("city",)))

    def test_all_zero_matches_full_game(self):
        def trace(bot):
            game,actions=simulate(53482,bots=[bot,*[Bot(67+r) for r in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(CounterofferBot(*self.base,Counteroffer(0,0,0,0))),trace(SnakeCardBot(*self.base)))

    def test_schema(self):
        with self.assertRaises(ValueError):
            read_counter(dict(counter=1,risk=float("inf"),urgency=1,breadth=0))
