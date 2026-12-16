import unittest
from dataclasses import replace

from planning_discard import Discard, DiscardPlanningBot, affordable, read_discard
from planning_v2 import LearnedPlanningBot, PlanningParameters
from resource_tracker import change
from run import Bot, simulate
from simulator import COSTS, Game


class DiscardPolicyTest(unittest.TestCase):
    def trace(self,bot):
        g,actions=simulate(19270,bots=[bot]+[Bot(127+i) for i in range(1,4)],resource_observers=True)
        self.assertIsNotNone(g.winner)
        return g.winner,actions

    def test_zero_weights_preserve_incumbent_trace(self):
        p=PlanningParameters()
        self.assertEqual(self.trace(LearnedPlanningBot(17,0,p)),self.trace(DiscardPlanningBot(17,0,p,Discard())))

    def test_preserves_city_materials(self):
        v=Game(13).view()
        buildings=list(v.buildings); buildings[0]=(0,1)
        v=replace(v,phase="discard",buildings=tuple(buildings),hand=(4,1,0,2,3))
        bot=DiscardPlanningBot(19,0,PlanningParameters(),Discard(progress=1,city=1))
        result=bot.choose(v)
        self.assertEqual(result.args,(4,1,0,0,0))
        self.assertEqual(change(v.hand,give=result.args),COSTS["city"])

    def test_large_hand_branch_stays_legal(self):
        v=replace(Game(13).view(),phase="discard",hand=(12,7,8,9,10))
        bot=DiscardPlanningBot(19,0,PlanningParameters(),Discard(1,.3,.5,.7,1))
        a=bot.choose(v)
        self.assertEqual(sum(a.args),sum(v.hand)//2)
        self.assertTrue(all(0<=d<=h for d,h in zip(a.args,v.hand)))

    def test_affordable_does_not_spend_needed_resource(self):
        self.assertTrue(affordable((2,0,0,2,2),COSTS["city"],(2,4,4,4,4),(19,)*5))
        self.assertFalse(affordable((0,0,0,3,2),COSTS["city"],(2,4,4,2,4),(19,)*5))

    def test_invalid_weights(self):
        with self.assertRaises(ValueError):
            read_discard({"progress":0,"next_roll":float("inf"),"reserve":0,"ports":0,"city":0})
