import json
from pathlib import Path
import unittest

from train_robber_coadaptation import CONTROL, DONOR, PROFILES, build, ranks


class RobberCoadaptationTests(unittest.TestCase):
    def test_factorial_cells_keep_protected_configuration(self):
        root=Path(__file__).resolve().parents[2]
        base=json.loads((root/"docs/models"/(CONTROL+".json")).read_text())
        head=json.loads((root/"experiments"/DONOR).read_text())["diagnostic_candidate"]["build_horizon"]
        for name in PROFILES:
            joint=build(base,name,head)
            only=build(base,name)
            self.assertEqual(joint["build_horizon"],head)
            self.assertNotEqual(joint["parameters"],base["parameters"])
            joint.pop("build_horizon")
            joint["architecture"]=only["architecture"]
            self.assertEqual(joint,only)
            self.assertEqual(joint["winning_offer"],base["winning_offer"])
            self.assertEqual(joint["commit_finish"],base["commit_finish"])
            self.assertNotIn("build_horizon",base)

    def test_selection_needs_all_controls_and_complete_games(self):
        def rows(w,unfinished=0):return [[1,w,4,unfinished,20],[2,w,4,0,20]]
        cells={"incumbent":rows(1),"head-only":rows(1)}
        for label in PROFILES:
            cells[label+"-only"]=rows(1)
            cells[label+"-joint"]=rows(2)
        panel={"mixed":cells,"strict":dict(cells)}
        self.assertTrue(all(v["eligible"] for v in ranks(panel).values()))
        k=next(iter(PROFILES))
        panel["mixed"][k+"-only"]=rows(3)
        self.assertFalse(ranks(panel)[k+"-joint"]["eligible"])
        panel["mixed"][k+"-only"]=rows(1,1)
        self.assertFalse(ranks(panel)[k+"-joint"]["eligible"])
