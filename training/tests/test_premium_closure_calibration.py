import unittest

import numpy as np
import training  # Expose grouped training modules.
from fit_premium_closure import average_precision, fit, predict, metrics


class PremiumClosureTests(unittest.TestCase):
    def test_logistic_calibration(self):
        x=np.array([[-2],[-1],[1],[2]])
        y=np.array([0,0,1,1])
        w=np.ones(4)
        p=predict(x,fit(x,y,w))
        self.assertTrue(np.all(np.diff(p)>0))
        self.assertLess(metrics(y,p,w,[(1,0,i) for i in range(4)])["brier"],.05)

    def test_equal_score_precision_does_not_depend_on_order(self):
        p=np.array([.5,.5])
        w=np.ones(2)
        self.assertEqual(average_precision(np.array([1,0]),p,w),.5)
        self.assertEqual(average_precision(np.array([0,1]),p,w),.5)
        self.assertIsNone(average_precision(np.zeros(2),p,w))
