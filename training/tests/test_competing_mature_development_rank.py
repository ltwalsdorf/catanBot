import unittest

from train_competing_mature_development_rank import gate, setup, vector
from train_competing_mature_development_rank import fw


class CompetingMatureDevelopmentTests(unittest.TestCase):
    def test_project_features_are_added_after_age_features(self):
        p={"x":[1,2],"age":[3,4],"progress":[5]}
        self.assertEqual(vector(p,"plain"),[1,2])
        self.assertEqual(vector(p,"age"),[1,2,3,4])
        self.assertEqual(vector(p,"progress"),[1,2,3,4,5])

    def test_equal_edit_alternatives_must_be_distinct_both_markets(self):
        b={"different":{"plain_equal":2,"age_equal":2},
           "wins":{"natural":[3,3],"age_equal":[3,3],"progress":[4,4]}}
        self.assertTrue(gate({"0":b,"1":b}))
        self.assertFalse(gate({"0":b,"1":{**b,"different":{"plain_equal":2,"age_equal":0}}}))

    def test_configured_bands_disjoint_with_all_seats_and_orders(self):
        # Setup also checks the exact incumbent digest.
        old=(fw.SEED,fw.BOARDS,fw.clock.SEED,fw.clock.BOARDS,fw.clock.QUOTA,
             fw.clock.fw.SEED,fw.clock.fw.BOARDS,fw.clock.fw.BUCKETS,fw.clock.fw.QUOTA)
        try:
            setup()
            a,b=fw.clock.fw.jobs("fit"),fw.clock.fw.jobs("hold")
            self.assertEqual(len(a),72*4*2)
            self.assertFalse({k[0] for k in a}&{k[0] for k in b})
            self.assertEqual({k[1] for k in a},set(range(6)))
        finally:
            (fw.SEED,fw.BOARDS,fw.clock.SEED,fw.clock.BOARDS,fw.clock.QUOTA,
             fw.clock.fw.SEED,fw.clock.fw.BOARDS,fw.clock.fw.BUCKETS,fw.clock.fw.QUOTA)=old
