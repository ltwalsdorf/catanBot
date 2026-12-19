import unittest
import numpy as np

from train_reliability_shrinkage import repeat_variance,train,pick


class ReliabilityTests(unittest.TestCase):
    def test_independent_half_products_preserve_direction_sign(self):
        self.assertEqual(repeat_variance([np.array([1,1,1,1])],[1]),1)
        self.assertEqual(repeat_variance([np.array([1,1,-1,-1])],[1]),-1)

    def test_nonpositive_signal_produces_neutral_predictions(self):
        p=dict(actions=[dict(x=[0]),dict(x=[1])],
               rollouts=[[[0,1],[1,1]],[[0,1],[1,1]],[[1,1],[0,1]],[[1,1],[0,1]]])
        m=train([dict(position=p,strict=b) for b in (False,True)])
        self.assertEqual(m["mean_shrink"],0)
        self.assertEqual(pick(p,m["heads"]["shrunk"]),0)
        self.assertEqual(m["heads"]["shrunk"],m["heads"]["neutral"])
