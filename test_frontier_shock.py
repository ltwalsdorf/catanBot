import unittest

from planning_frontier_shock import portfolio, resilience, settings


class FrontierShockTests(unittest.TestCase):
    def test_shared_cut_erases_both_adjacent_destinations(self):
        vals={4:3.,6:2.,7:1.}
        self.assertAlmostEqual(resilience(vals,[{4,6,8}],True),1.)
        self.assertAlmostEqual(resilience(vals,[{4,6,8}],False),2.33)

    def test_different_rival_moves_not_combined(self):
        vals={1:4.,2:3.,3:2.}
        self.assertAlmostEqual(resilience(vals,[{1,9},{2,8}],True),3.66)
        self.assertAlmostEqual(resilience(vals,[],True),portfolio(vals.values()))

    def test_no_reachable_site_is_zero(self):
        self.assertEqual(resilience({},[{1,2}],True),0.)

    def test_settings_bounds(self):
        self.assertEqual(settings({"joint":True,"weight":8}),(True,8))
        for cfg in ({"joint":1,"weight":3},{"joint":True,"weight":True},
                    {"joint":False,"weight":-1},{"joint":True,"weight":float("nan")}):
            with self.assertRaises(ValueError):
                settings(cfg)
