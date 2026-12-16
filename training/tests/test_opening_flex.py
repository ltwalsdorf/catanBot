from unittest import TestCase
from planning_opening_flex import CAP, objective, outcomes, settings

class OpeningFlexTests(TestCase):
    def test_switching_pays_only_when_options_differ(self):
        city=(0,0,0,2,3)
        buy=(0,0,1,1,1)
        w=(1,1,.5,.15)
        self.assertEqual(objective(((city,1.),),w),(1.,1.))
        self.assertEqual(objective(((city,.5),(buy,.5)),w),(.75,.5))

    def test_correlated_roll_preserves_joint_and_mass(self):
        bundle=(3,3,0,0,0)
        rows=outcomes((0,)*5,(((0,)*5,30),(bundle,6)),2)
        self.assertAlmostEqual(sum(p for _,p in rows),1.)
        self.assertTrue(all(h[0]==h[1] and h[0]<=CAP[0] for h,_ in rows))
        self.assertAlmostEqual(dict(rows)[(2,2,0,0,0)],1-(30/36)**2)

    def test_checkpoint_values(self):
        self.assertEqual(settings({"flexible":True,"weight":4.}),(True,4.))
        for c in (None,{"flexible":1,"weight":4.},{"flexible":True,"weight":float("nan")}):
            with self.assertRaises(ValueError):
                settings(c)
