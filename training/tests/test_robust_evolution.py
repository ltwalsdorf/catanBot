from copy import deepcopy
from math import exp
import unittest

from train_robust_evolution import BOUNDS, compare, config, initial, resample
from planning_v2 import PlanningParameters


class RobustEvolutionTests(unittest.TestCase):
    def setUp(self):
        self.control = {"architecture": "planning-winning-offer-v1",
                        "parameters": {k: 1.0 for k in vars(PlanningParameters())},
                        "commit_finish": {"budget": 670},
                        "winning_offer": {"max_pay": 3}}

    def test_only_ordinary_coefficients_can_move(self):
        base = deepcopy(self.control)
        weights = base["parameters"]
        cfg = config(self.control, {k: 2. for k in weights})
        self.assertEqual(base, self.control)
        self.assertEqual({k:v for k,v in cfg.items() if k != "parameters"},
                         {k:v for k,v in base.items() if k != "parameters"})
        for k,v in cfg["parameters"].items():
            self.assertAlmostEqual(v, weights[k]*exp(BOUNDS), places=6)

    def test_reproducible_populations_and_retested_elites(self):
        pop = initial(self.control)
        self.assertEqual(pop, initial(self.control))
        self.assertEqual(12,len(pop))
        for g,want in [(1,10),(2,7)]:
            other, distribution = resample(g,self.control,pop)
            self.assertEqual(want,len(other))
            self.assertEqual(pop[:2], other[:2])
            self.assertEqual(other, resample(g,self.control,pop)[0])
            self.assertEqual(set(distribution["log_means"]), set(self.control["parameters"]))
            pop=other

    def test_fit_penalizes_opponent_specific_regression(self):
        def panel(w):
            return {"incumbent": [[k,2,4,0,20] for k in range(20)],
                    "stable": [[k,2+(k<2),4,0,20] for k in range(20)],
                    "spiky": [[k,2+w*(k<5),4,0,20] for k in range(20)]}
        d=compare([("stable",self.control),("spiky",self.control)],
                  {"mixed":panel(1),"strict":panel(-2),"mirror":panel(1)},self.control)
        self.assertGreater(d["stable"]["fitness"],d["spiky"]["fitness"])
        self.assertTrue(d["stable"]["eligible"])
        self.assertFalse(d["spiky"]["eligible"])
