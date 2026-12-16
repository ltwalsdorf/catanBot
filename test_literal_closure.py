import unittest

from planning_literal_closure import FEATURES,probability,settings


class LiteralClosureTests(unittest.TestCase):
    def test_probability_is_bounded(self):
        self.assertEqual(probability([0.]*len(FEATURES),[1.]*len(FEATURES)),.5)
        self.assertLess(probability([-1.],[800.]),.001)
        self.assertGreater(probability([1.],[800.]),.999)

    def test_runtime_config(self):
        w=[0.]*len(FEATURES)
        self.assertEqual(settings({"weights":w,"floor":.075}),(tuple(w),.075))
        with self.assertRaises(ValueError):settings({"weights":[0.],"floor":.075})
        with self.assertRaises(ValueError):settings({"weights":w,"floor":float("nan")})
