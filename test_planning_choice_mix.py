from dataclasses import replace
import unittest

from planning_cards import Cards
from planning_choice_mix import ChoiceMixBot,FEATURES,features,options,read_mix
from planning_counteroffer import Counteroffer
from planning_monopoly import Monopoly,MonopolyBot
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,Game


class ChoiceMixTest(unittest.TestCase):
    def setUp(self):
        self.args=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,0),
                   Counteroffer(2,.3,.1,0),Monopoly(.5,.5,.5,2,2))

    def bot(self,kind="roll",scale=17):
        return ChoiceMixBot(*self.args,read_mix({"weights":[int(f==kind+":base") for f in FEATURES],"scale":scale}))

    def test_can_rerank_hold_or_play_when_both_legal(self):
        g=Game(12)
        g.turn=12
        g.phase="roll"
        g.players[0].development=[("knight",1)]
        v=g.view()
        self.assertEqual(self.bot().choose(v),Action("roll"))
        self.assertEqual(self.bot("knight").choose(v),Action("knight"))
        self.assertEqual(self.bot(scale=0).choose(v),Action("knight"))

    def test_keeps_immediate_win(self):
        g=Game(32)
        g.turn=12
        g.phase="roll"
        g.players[0].development=[("knight",1)]
        g.players[0].knights=2
        v=replace(g.view(),scores=(8,7,6,5))
        a=Action("knight")
        self.assertEqual(options(self.bot(),v,a)[1],())
        self.assertEqual(self.bot().choose(v),a)

    def test_features_ignore_opponent_development_identity(self):
        g=Game(33)
        g.phase="main"
        g.players[0].cards=[0,0,2,2,2]
        a=Action("buy")
        g.players[1].development=[("knight",1)]
        first=features(self.bot(),g.view(),a)
        g.players[1].development=[("point",1)]
        self.assertEqual(first,features(self.bot(),g.view(),a))
        self.assertEqual(len(first),len(FEATURES))

    def test_reject_invalid_weights(self):
        with self.assertRaises(ValueError):
            read_mix(dict(weights=[0],scale=1))

    def test_zero_scale_preserves_actions(self):
        def trace(b):
            g,acts=simulate(58038,bots=[b,*[Bot(19+i) for i in range(3)]],resource_observers=True)
            self.assertIsNotNone(g.winner)
            return acts
        self.assertEqual(trace(self.bot(scale=0)),trace(MonopolyBot(*self.args)))
