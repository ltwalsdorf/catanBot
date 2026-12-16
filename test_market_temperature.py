from unittest import TestCase
from planning_market_temperature import reweight,settings

class MarketTemperatureTests(TestCase):
    def test_singleton_untouched(self):
        only={(0,1,0,0,0):1.}
        self.assertIs(reweight(only,True,.8),only)

    def test_ambiguous_reweights_but_keeps_feasible_support(self):
        raw={"major":.8,"minor":.2}
        fixed=reweight(raw,False,.85)
        adaptive=reweight(raw,True,.85)
        self.assertEqual(set(adaptive),set(raw))
        self.assertAlmostEqual(sum(adaptive.values()),1.)
        self.assertTrue(.2<adaptive["minor"]<fixed["minor"]<.5)
        self.assertEqual(reweight({"major":.5,"minor":.5},True,.85),{"major":.5,"minor":.5})

    def test_identity_and_invalid_config(self):
        raw={"major":.8,"minor":.2}
        self.assertIs(reweight(raw,True,0),raw)
        self.assertEqual(settings({"adaptive":True,"strength":.45}),(True,.45))
        with self.assertRaises(ValueError):
            settings({"adaptive":True,"strength":float("nan")})
