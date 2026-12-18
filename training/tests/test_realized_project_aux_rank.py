from types import SimpleNamespace
import unittest

import numpy as np
import training
import train_realized_project_aux_rank as t


class RealizedProjectAuxRankTest(unittest.TestCase):
    def test_zero_is_valid_completion_turn(self):
        np.testing.assert_array_equal(t.target([[[0,50,None],[1,30,0]]]),[1,1])

    def test_fit_support_requires_both_regimes_and_fraction(self):
        strong={"win_discordant":20,"distinguished":6}
        thin={"win_discordant":50,"distinguished":6}
        self.assertTrue(t.supported({"False":strong,"True":strong}))
        self.assertFalse(t.supported({"False":strong,"True":thin}))

    def test_only_real_eligible_city_sites_nominated(self):
        from unittest.mock import patch
        v=SimpleNamespace(seat=0,buildings=((0,1),(1,1),None),hand=(0,0,0,1,2))
        with patch.object(t,"access",return_value=(2,)):
            v.roads=()
            picked=t.project(SimpleNamespace(score=lambda *_:0.),v)
        self.assertEqual(picked,t.Action("city",(0,)))
