from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from planning_port_branch import branch, settings


class PortBranchTests(TestCase):
    def test_prefer_open_port_but_keep_an_inland_fallback(self):
        v=SimpleNamespace(roads=(None,None),seat=0)
        pips=(3,3,2,2,0)
        profiles=((pips,(),()),(pips,(),(None,)),(pips,(),()))
        b=((0,1),None,None)
        with patch("planning_port_branch.road_expansion_sites",return_value=((1,1),(2,1))):
            self.assertEqual(branch(v,0,b,profiles),1)
        with patch("planning_port_branch.road_expansion_sites",return_value=((2,1),)):
            self.assertAlmostEqual(branch(v,0,b,profiles),.68)
        with patch("planning_port_branch.road_expansion_sites",return_value=()):
            self.assertEqual(branch(v,0,b,profiles),0)

    def test_profile_validation(self):
        self.assertEqual(settings({"mode":"floor"}),"floor")
        with self.assertRaises(ValueError):
            settings({"mode":"unsupported"})
