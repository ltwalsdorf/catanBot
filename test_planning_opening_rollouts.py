import unittest

from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_monopoly import Monopoly,MonopolyBot
from planning_opening_rollouts import OpeningRolloutBot,features,FEATURES,KEYS,parse_opening
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Game


class OpeningRolloutTest(unittest.TestCase):
    def setUp(self):
        self.common=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),
                     Counteroffer(2,.3,.1,0),Monopoly(1.45,.83,.15,3.9,1.62))

    def test_correct_stage_features(self):
        g=Game(37)
        b=OpeningRolloutBot(*self.common,((.04,)*len(FEATURES),10))
        for _ in range(16):
            v=g.view()
            if v.phase=="setup_settlement" and v.seat==0:
                first=sum(q is not None and q[0]==0 for q in v.buildings)==0
                for a in v.actions:
                    f=features(b,v,a.args[0])
                    self.assertEqual(len(f),len(FEATURES))
                    if first:
                        self.assertEqual(sum(f[len(KEYS):]),0)
                    else:
                        self.assertEqual(sum(f[:len(KEYS)]),0)
                self.assertIn(b.choose(v),v.actions)
            g.step(v.actions[0])

    def test_zero_matches_full_game(self):
        def trace(bot):
            game,actions=simulate(74045,bots=[bot,*[Bot(77+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(OpeningRolloutBot(*self.common,((1.,)*len(FEATURES),0))),trace(MonopolyBot(*self.common)))

    def test_type_and_shape(self):
        with self.assertRaises(ValueError):
            parse_opening(dict(weights=[0.],scale=10))
