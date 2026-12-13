from dataclasses import replace
import unittest

from board import TILES
from planning_build_pair import BuildPair,BuildPairBot,read_pair,remaining_cost,roll_outcomes,successors
from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_monopoly import Monopoly,MonopolyBot
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,COSTS,Game


class BuildPairTest(unittest.TestCase):
    def setUp(self):
        self.args=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),
                   Counteroffer(2,.3,.1,0),Monopoly(.5,.5,.5,2,2))

    def test_exact_solo_shortage_and_shared_shortage(self):
        g=Game(83)
        tile=next(i for i,n in enumerate(g.board.numbers) if n)
        target=g.board.numbers[tile]
        r=g.board.resources[tile]
        a,b,*_=TILES[tile]
        g.buildings[a]=(0,2)
        stock=tuple(1 if i==r else 0 for i in range(5))
        numbers=[n for n in range(2,13) if n!=7]
        row=lambda: roll_outcomes(g.board,tuple(g.buildings),g.robber,0,stock)[numbers.index(target)]
        _,own,left=row()
        self.assertEqual(own[r],1)
        self.assertEqual(left[r],0)
        g.buildings[b]=(1,1)
        _,own,left=row()
        self.assertEqual(own[r],0)
        self.assertEqual(left[r],1)
        g.buildings[b]=None
        g.robber=tile
        self.assertEqual(row()[1][r],0)

    def test_port_may_complete_second_build_without_spending_needed_card(self):
        hand=(3,1,1,1,0)
        bank=(1,1,1,1,1)
        goal=COSTS["settlement"]
        self.assertEqual(remaining_cost(hand,bank,(2,4,4,4,4),goal,1),0)
        self.assertEqual(remaining_cost(hand,bank,(3,4,4,4,4),goal,1),0)
        hand=(3,0,1,1,0)
        self.assertEqual(remaining_cost(hand,bank,(3,4,4,4,4),goal,1),1)
        self.assertEqual(remaining_cost(hand,bank,(2,4,4,4,4),goal,1),0)
        self.assertEqual(remaining_cost(hand,(1,0,1,1,1),(2,4,4,4,4),goal,1),1)

    def test_city_slot_and_immediate_win(self):
        g=Game(32)
        g.phase="main"
        g.buildings[4]=(0,1)
        g.players[0].cards=[0,0,0,2,3]
        self.assertIn("city",dict(successors(g.board,tuple(g.buildings),tuple(g.roads),0)))
        g.buildings[4]=(0,2)
        self.assertNotIn("city",dict(successors(g.board,tuple(g.buildings),tuple(g.roads),0)))
        g.buildings[4]=(0,1)
        v=replace(g.view(),scores=(9,7,6,5))
        a=Action("city",(4,))
        b=BuildPairBot(*self.args,BuildPair(2,2,2,2,2))
        self.assertEqual(b.score(v,a),MonopolyBot(*self.args).score(v,a))
        self.assertEqual(b.choose(v),a)

    def test_zero_weights_reproduce_incumbent_actions(self):
        def trace(bot):
            match,actions=simulate(28096,bots=[bot,*[Bot(19+i) for i in range(3)]],resource_observers=True)
            self.assertIsNotNone(match.winner)
            return actions
        self.assertEqual(trace(BuildPairBot(*self.args,BuildPair(0,0,0,0,0))),trace(MonopolyBot(*self.args)))

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            read_pair(dict(sequence=1,production=1,contest=1,ports=-1,city=1))
