import unittest
from dataclasses import replace

from planning_robber import FEATURES,RobberPlanningBot,features,read_correction
from planning_v2 import LearnedPlanningBot,PlanningParameters
from run import Bot,simulate
from simulator import Action,Game


class RobberPolicyTest(unittest.TestCase):
    def test_no_correction_preserves_full_game(self):
        p=PlanningParameters()
        def run(b):
            g,trace=simulate(9107,bots=[b]+[Bot(i+19) for i in range(1,4)],resource_observers=True)
            self.assertIsNotNone(g.winner)
            return g.winner,trace
        self.assertEqual(run(LearnedPlanningBot(85,0,p)),run(RobberPlanningBot(85,0,p,((0,)*len(FEATURES),0))))

    def test_changes_only_robber_scores(self):
        v=Game(157).view()
        buildings=list(v.buildings)
        tile=next(i for i,n in enumerate(v.board.numbers) if n)
        from board import TILES
        buildings[TILES[tile][0]]=(1,2)
        v=replace(v,buildings=tuple(buildings),scores=(5,9,3,4),hand_sizes=(2,3,0,0))
        a=Action("robber",(tile,1))
        p=PlanningParameters()
        base=LearnedPlanningBot(1,0,p)
        bot=RobberPlanningBot(1,0,p,((.1,)*len(FEATURES),6))
        self.assertEqual(len(features(bot,v,a)),len(FEATURES))
        self.assertGreater(bot.score(v,a),base.score(v,a))
        self.assertEqual(bot.score(v,Action("end")),base.score(v,Action("end")))

    def test_reject_bad_weights(self):
        with self.assertRaises(ValueError):read_correction({"weights":[float('nan')]*len(FEATURES),"scale":50})
