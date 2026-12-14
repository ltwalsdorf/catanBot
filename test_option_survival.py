from unittest import TestCase
from planning_option_survival import configure,option_value,shock,signal
class TestOptionSurvival(TestCase):
    def test_empty_hand_and_enumerated_theft(self):
        m=(("city",5.),("settlement",4.5))
        h=(1,0,0,2,3)
        a,b=shock(h,m)
        values=[option_value(h[:i]+(n-1,)+h[i+1:],m)*n/sum(h) for i,n in enumerate(h) if n]
        self.assertAlmostEqual(a,sum(values))
        self.assertLessEqual(b,a)
        self.assertLessEqual(a,option_value(h,m))
        self.assertEqual(shock((0,)*5,m),(option_value((0,)*5,m),)*2)
    def test_portfolio_does_not_add_two_funded_builds(self):
        h=(1,1,1,3,3)
        self.assertAlmostEqual(option_value(h,(("city",5),("settlement",4.5))),5+.24*4.5)
    def test_control_and_stress_scales(self):
        self.assertAlmostEqual(signal((5.,3.,1.,0),"plain"),5.)
        self.assertAlmostEqual(signal((5.,3.,1.,0),"steal"),3.8)
        self.assertAlmostEqual(signal((5.,3.,1.,0),"mixed"),3.3)
        self.assertEqual(configure(dict(mode="plain",weight=0)),("plain",0))
        with self.assertRaises(ValueError):configure(dict(mode="mixed",weight=float("nan")))
