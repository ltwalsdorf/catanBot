import unittest
from dataclasses import replace

from planning_main import FEATURES, KINDS, PER_ACTION, MainPlanningBot, correction, features
from planning_v2 import LearnedPlanningBot, PlanningParameters
from run import Bot, simulate
from simulator import Action,Game


class MainTurnPolicyTest(unittest.TestCase):
    def trace(self,bot):
        g,actions=simulate(6466,bots=[bot]+[Bot(40+i) for i in range(1,4)],resource_observers=True)
        self.assertIsNotNone(g.winner)
        return g.winner,actions

    def test_no_correction_identical_to_incumbent(self):
        p=PlanningParameters()
        a=LearnedPlanningBot(76,0,p)
        b=MainPlanningBot(76,0,p,((0,)*len(FEATURES),0))
        self.assertEqual(self.trace(a),self.trace(b))

    def test_sparse_features_and_relative_saving(self):
        p=PlanningParameters()
        w=[0.]*len(FEATURES)
        w[KINDS.index("end")*len(PER_ACTION)]=.5
        bot=MainPlanningBot(3,0,p,(tuple(w),6))
        view=replace(Game(33).view(),phase="main",hand=(1,1,1,1,1))
        f=features(bot,view,Action("buy"))
        self.assertEqual(len(f),len(FEATURES))
        self.assertFalse(any(f[len(PER_ACTION):]))
        self.assertEqual(bot.score(view,Action("end")),3.)
        self.assertEqual(bot.score(replace(view,phase="roll"),Action("roll")),0.)

    def test_immediate_winning_city_unchanged(self):
        p=PlanningParameters()
        w=[-.5]*len(FEATURES)
        bot=MainPlanningBot(3,0,p,(tuple(w),50))
        view=replace(Game(33).view(),phase="main",scores=(9,4,4,4))
        self.assertGreater(bot.score(view,Action("city",(0,))),999)

    def test_weight_shape(self):
        with self.assertRaises(ValueError):
            correction({"weights":[],"scale":25})
