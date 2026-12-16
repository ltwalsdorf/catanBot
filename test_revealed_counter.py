import unittest
from planning_revealed_counter import posterior,settings,term_estimate


class RevealedCounterTest(unittest.TestCase):
    def test_conditioning_on_originating_offer_removes_impossible_particle(self):
        h0=(1,0,0,0,0); h1=(2,1,0,0,0)
        belief={h0:2.,h1:3.}
        self.assertEqual(posterior(belief,(0,1,0,0,0),True),((h1,1.),))
        self.assertEqual(posterior(belief,(0,1,0,0,0),False),((h0,.4),(h1,.6)))

    def test_empty_or_unsupported_condition_uses_fallback(self):
        h=(0,0,0,0,2)
        self.assertEqual(posterior({},(0,1,0,0,0),True),())
        self.assertEqual(posterior({h:1},(0,1,0,0,0),True),((h,1.),))

    def test_closure_never_counts_unpayable_terms(self):
        weighted=(((0,1,0,0,0),.4),((0,2,0,1,0),.6))
        pay,close=term_estimate(weighted,(1,0,0,0,0),(0,2,0,0,0),(),1)
        self.assertEqual(pay,.6)
        self.assertGreater(close,0)
        self.assertLess(close,pay)
        self.assertEqual(term_estimate(weighted,(1,0,0,0,0),(0,0,2,0,0),(),1),(0,0))

    def test_schema(self):
        for x in ({"condition":1,"weight":1},{"condition":False,"weight":float("inf")}):
            with self.assertRaises(ValueError):
                settings(x)
