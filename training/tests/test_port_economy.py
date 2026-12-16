import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from planning_port_economy import ARCH, economy, policy, settings, spare_pairs
from simulator import Action


class PortEconomyTests(TestCase):
    def test_rate_benefit_requires_unowned_resource_and_viable_launch(self):
        profiles = [((3,3,0,2,1),(),()),((2,2,6,0,0),(),()),((0,0,4,2,0),(),())]
        board=SimpleNamespace(ports=(),resources=(2,2,1),numbers=(6,8,9))
        v=SimpleNamespace(board=board,buildings=((0,1),None,None),seat=0)
        with patch("planning_port_economy.TOUCHES",((0,),(1,2),(0,2))):
            near=economy(v,profiles,0,1,2,1,2)
            self.assertGreater(near,.2)
            self.assertAlmostEqual(economy(v,profiles,0,1,2,2,2),.48*near)
            self.assertEqual(economy(v,profiles,0,1,2,1,0),0)
            profiles[1]=(profiles[1][0],(),(2,))
            self.assertEqual(economy(v,profiles,0,1,2,1,2),0)

    def test_reserved_resource_is_not_counted_as_sellable(self):
        self.assertEqual(spare_pairs(0,2),0)
        self.assertEqual(spare_pairs(0,3),1)
        self.assertEqual(spare_pairs(36,1),4)

    def test_normal_play_preserves_champion_action(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        b=policy(1,0,{**cfg,"architecture":ARCH,"port_economy":{"mode":"joint"}})
        end=Action("end")
        with patch("planning_port_economy.FirstPortRoadBot.choose",return_value=end):
            self.assertEqual(b.choose(SimpleNamespace(phase="main")),end)
        with self.assertRaises(ValueError):
            settings({"mode":"generic-three-for-one"})
