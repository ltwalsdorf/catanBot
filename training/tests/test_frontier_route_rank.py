"""Public funding odds preserve the joint distribution of each simulated roll."""
import unittest
import training
from train_frontier_route_rank import funded


class FrontierRouteTests(unittest.TestCase):
    def test_joint_payoff_is_not_independent_by_resource(self):
        missing=(1,1,0,0,0)
        payouts=((6,(1,1,0,0,0)),(30,(0,0,0,0,0)))
        self.assertAlmostEqual(funded(missing,payouts),1-(30/36)**4)

    def test_unavailable_production_cannot_help(self):
        self.assertEqual(funded((0,1,0,0,0),((36,(1,0,0,0,0)),)),0)

    def test_joint_funding_requires_distinct_rolls(self):
        payouts=((18,(1,0,0,0,0)),(18,(0,1,0,0,0)))
        self.assertEqual(funded((1,1,0,0,0),payouts,1),0)
        self.assertEqual(funded((1,1,0,0,0),payouts,2),.5)


if __name__=="__main__":
    unittest.main()
