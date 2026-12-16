import unittest

from planning_robber_clock_hazard import attribution_hist,hazard_access,configure
from planning_robber_clock import access
from simulator import bundle


class HazardAttributionTests(unittest.TestCase):
    def test_six_after_seven_is_not_blocked_by_the_original_robber(self):
        z=bundle([])
        treat=bundle([3])
        blocked=((z,36),)
        open_=((z,31),(treat,5))
        hist=dict(attribution_hist(blocked,open_,2))
        self.assertAlmostEqual(hist[treat],6*5/36**2)  # [7,6] only.
        self.assertAlmostEqual(sum(hist.values()),1.)
        self.assertAlmostEqual(sum(w for h,w in attribution_hist(open_,blocked,2) if h[3]),1-(31/36)**2-6*5/36**2)  # [6,7] counts; [7,6] does not.
        self.assertAlmostEqual(sum(w for h,w in attribution_hist(open_,open_,2) if h[3]),1-(31/36)**2)

    def test_ordinary_zero_income_does_not_end_the_block(self):
        z=bundle([])
        treat=bundle([4])
        no_income=((z,36),)
        open_=((z,31),(treat,5))
        for rolls in range(6):
            t=attribution_hist(no_income,open_,rolls)
            self.assertAlmostEqual(sum(w for _,w in t),1.)
        self.assertEqual(dict(attribution_hist(no_income,open_,1)),{z:1.})
        self.assertEqual(attribution_hist(no_income,no_income,5),((z,1.),))

    def test_shared_neutral_matches_frozen_process_when_same(self):
        z=bundle([])
        treat=bundle([3,4])
        h=bundle([3,4,4])
        hist=((z,31),(treat,5))
        self.assertEqual(hazard_access(hist,hist,4,h,("city",),True),access(hist,4,h,("city",),True))
        with self.assertRaises(ValueError):configure({"clock":{},"continuation":"look up actual cards"})
