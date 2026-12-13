from collections import Counter
from dataclasses import replace
import unittest

from planning_buy_rollouts import BuyRolloutBot, FEATURES, features, read_buy_fit
from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_monopoly import Monopoly, MonopolyBot
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot, simulate
from simulator import Action,Game


class BuyRolloutsTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),
                   Counteroffer(2,.3,.1,0),Monopoly(.5,.5,.5,2,2))
        self.w=[1.] + [0.]*(len(FEATURES)-1)

    def test_buy_reranks_only_a_purchase_and_preserves_direct_win(self):
        g=Game(32)
        g.phase="main"
        g.buildings[4]=(0,1)
        g.players[0].cards=[0,0,2,3,4]
        view=replace(g.view(),scores=(9,7,6,5))
        b=BuyRolloutBot(*self.base,read_buy_fit({"weights":self.w,"scale":4.}))
        base=MonopolyBot(*self.base)
        self.assertAlmostEqual(b.score(view,Action("buy"))-base.score(view,Action("buy")),4.)
        self.assertEqual(b.score(view,Action("city",(4,))),base.score(view,Action("city",(4,))))
        self.assertEqual(b.choose(view),Action("city",(4,)))

    def test_deck_features_use_own_point_not_rival_hidden_card(self):
        g=Game(33)
        g.players[0].cards=[0,0,1,1,1]
        g.players[1].development=[("knight",1)]
        view=replace(g.view(),scores=(9,7,6,5),development_remaining=23)
        x=dict(zip(FEATURES,features(view,Counter())))
        self.assertEqual(x["winning_draw"],x["point_draw"])
        g.players[1].development=[("point",1)]
        other=replace(g.view(),scores=view.scores,development_remaining=23)
        self.assertEqual(features(view,Counter()),features(other,Counter()))
        changed=replace(view,development=(("point",2),),development_sizes=(1,1,0,0))
        self.assertLess(dict(zip(FEATURES,features(changed,Counter())))["point_draw"],x["point_draw"])

    def test_zero_preserves_incumbent_actions(self):
        def trace(b):
            g,actions=simulate(560233,bots=[b,*[Bot(19+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(g.winner)
            return actions
        self.assertEqual(trace(BuyRolloutBot(*self.base,read_buy_fit({"weights":self.w,"scale":0}))),
                         trace(MonopolyBot(*self.base)))

    def test_reject_bad_parameters(self):
        with self.assertRaises(ValueError):
            read_buy_fit({"weights":[0.],"scale":10})
