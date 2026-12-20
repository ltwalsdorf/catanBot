import unittest

from simulator import COSTS
from train_joint_project_options import funded, option_counts


class JointProjectOptionsTest(unittest.TestCase):
    def test_simultaneous_option_count_not_sum_of_marginals(self):
        cost=tuple(max(a,b) for a,b in zip(COSTS["city"],COSTS["buy"],strict=True))
        result=option_counts([(6,[0]*5,[0]*5)],cost,[4]*5,{"city","buy"})
        self.assertEqual(result,(12,12,0,12,0,12))

    def test_pair_has_disjoint_costs_and_does_not_double_spend(self):
        cost=tuple(a+b for a,b in zip(COSTS["city"],COSTS["buy"],strict=True))
        result=option_counts([(6,[0]*5,[0]*5)],cost,[4]*5,{"city","buy"})
        self.assertEqual(result,(12,12,12,12,0,12))

    def test_exchange_requires_actual_bank_stock_and_surplus(self):
        self.assertEqual(funded([0,0,0,3,3],COSTS["city"],[0]*5,[4]*5),2)
        self.assertEqual(funded([4,0,0,1,3],COSTS["city"],[0,0,0,1,0],[4]*5),1)
        self.assertEqual(funded([4,0,0,1,3],COSTS["city"],[0]*5,[4]*5),0)
