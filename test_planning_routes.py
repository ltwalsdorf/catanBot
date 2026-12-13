import unittest

from planning_routes import RoutePlanningBot, Routes, expected_time, read_routes
from planning_v2 import LearnedPlanningBot, PlanningParameters
from run import Bot, simulate
from simulator import COSTS


class RoutePolicyTest(unittest.TestCase):
    def trace(self,bot):
        g,steps=simulate(8751,bots=[bot]+[Bot(82+i) for i in range(1,4)],resource_observers=True)
        self.assertIsNotNone(g.winner)
        return g.winner,steps

    def test_warm_start_equivalence(self):
        p=PlanningParameters()
        self.assertEqual(self.trace(RoutePlanningBot(9,0,p,Routes())),self.trace(LearnedPlanningBot(9,0,p)))

    def test_route_model_finishes(self):
        self.assertTrue(self.trace(RoutePlanningBot(9,0,PlanningParameters(),Routes(.8,.7,.6,1.5,1.3)))[1])

    def test_resource_and_port_timing(self):
        city=COSTS['city']; rates=(.17,.06,.12,.24,.10)
        self.assertEqual(expected_time(city,city,rates,(4,4,4,4,4)),0)
        self.assertGreater(expected_time((0,0,0,2,2),city,rates,(4,4,4,4,4)),
                           expected_time((0,0,0,1,3),city,rates,(4,4,4,4,4)))
        self.assertEqual(expected_time((2,0,0,2,2),city,rates,(2,4,4,4,4)),0)

    def test_reject_bad_weights(self):
        with self.assertRaises(ValueError):
            read_routes({"expansion":0,"city":0,"army":0,"preserve":float("nan"),"commit":0})
