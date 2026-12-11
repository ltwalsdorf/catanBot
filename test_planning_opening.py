import unittest

from planning_opening import Opening, OpeningPlanningBot, opening_features, read_opening
from planning_v2 import LearnedPlanningBot, PlanningParameters
from run import Bot, simulate
from simulator import Game


class OpeningPolicyTest(unittest.TestCase):
    def test_zero_weights_preserve_entire_incumbent_game(self):
        p=PlanningParameters()
        a=LearnedPlanningBot(44,0,p)
        b=OpeningPlanningBot(44,0,p,Opening())
        g1,x=simulate(316,bots=[a]+[Bot(110+i) for i in range(1,4)],resource_observers=True)
        g2,y=simulate(316,bots=[b]+[Bot(110+i) for i in range(1,4)],resource_observers=True)
        self.assertEqual(x,y)
        self.assertEqual(g1.winner,g2.winner)

    def test_feature_policy_completes_seeded_game(self):
        p=PlanningParameters()
        player=OpeningPlanningBot(44,0,p,Opening(.35,.45,.3,.32,.4,.45))
        g,x=simulate(329,bots=[player]+[Bot(200+i) for i in range(1,4)],resource_observers=True)
        self.assertIsNotNone(g.winner)
        self.assertTrue(x)

    def test_opening_uses_visible_board_and_legal_site(self):
        game=Game(7)
        v=game.view()
        z=opening_features(v.board,v.buildings,0,v.actions[0].args[0])
        self.assertEqual(len(z),6)
        self.assertEqual(z[-1],0)
        with self.assertRaises(ValueError):read_opening({"city":100})
