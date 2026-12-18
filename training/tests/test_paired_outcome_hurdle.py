import unittest

import numpy as np
import training
import train_paired_outcome_hurdle as t


class PairedOutcomeHurdleTest(unittest.TestCase):
    def test_expected_effect_preserves_zero_mass(self):
        model=dict(ridge=dict(center=[0.],scale=[1.]),changes=[0.,0.],direction=[1.,0.])
        pm,p0,pp=t.probabilities(model,[0.])
        self.assertAlmostEqual(pm+p0+pp,1.)
        self.assertAlmostEqual(p0,.5)
        self.assertAlmostEqual(pp-pm,.5*(2*t.sigmoid(1.)-1))

    def test_fit_support_checks_both_signs_in_both_regimes(self):
        q={"outcomes":[[[1,28],[0,28]],[[0,31],[1,31]],[[1,31],[1,31]]]*6}
        ordinary=dict(position=q,strict=False)
        strict=dict(position=q,strict=True)
        self.assertFalse(t.sufficient(t.support([ordinary])))
        self.assertTrue(t.sufficient(t.support([ordinary,strict])))

    def test_regularized_solver_recovers_monotone_direction(self):
        x=np.array([[1.,0.],[1.,0.],[1.,1.],[1.,1.]])
        y=np.array([0,0,1,1])
        w=t.logistic(x,y,len(y))
        self.assertGreater(w[1],0.)
        self.assertTrue(np.all(np.isfinite(w)))
