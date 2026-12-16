from unittest import TestCase
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from matchup_gradient import EPS,H,REGIMES,directions,apply,matched

class MatchupGradientTest(TestCase):
    def test_orthogonal_and_safe_config(self):
        self.assertTrue(np.array_equal(H.T@H,4*np.eye(4)))
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        frozen=deepcopy(c)
        z=apply(c,[.2,-.15,.15,-.2])
        self.assertEqual(c,frozen)
        self.assertEqual(z["commit_finish"],c["commit_finish"])
        self.assertEqual(z["winning_offer"],c["winning_offer"])
        self.assertNotEqual(z["parameters"],c["parameters"])
        with self.assertRaises(ValueError):apply(c,[1,0,0,0])
    def test_matched_boards_and_common_sign(self):
        d={}
        for mode in REGIMES:
            d[mode]={}
            for i in range(4):
                d[mode][f"axis{i}:1"]=[[j,3,4,0,20] for j in range(5)]
                d[mode][f"axis{i}:-1"]=[[j,1,4,0,20] for j in range(5)]
        z=directions(d)
        self.assertGreater(z["balanced"][0],0.)
        self.assertAlmostEqual(z["pooled"][0],1.)
        self.assertTrue(all(x>0 for x in z["balanced_projection"]))
        with self.assertRaises(ValueError):matched([[1,1,4,0,20]],[[2,1,4,0,20]])
