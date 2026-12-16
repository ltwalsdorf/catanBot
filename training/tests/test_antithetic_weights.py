import json
from pathlib import Path
import unittest
import numpy as np
from antithetic_weights import AXES,REGIMES,config,gradient,matrix,population,proposals

class AntitheticWeightTests(unittest.TestCase):
    def setUp(self):
        self.control=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())

    def test_walsh_signs_are_balanced_and_orthogonal(self):
        H=matrix()
        self.assertEqual(H.shape,(8,7))
        np.testing.assert_array_equal(H.sum(axis=0),np.zeros(7))
        np.testing.assert_array_equal(H.T@H,8*np.eye(7))
        self.assertEqual(len(population(self.control)),16)

    def test_antithetic_difference_recovers_known_reward_direction(self):
        H=matrix()
        rows={f"d{i}:{s:+d}":[[seed,2+int(s)*int(h[0]),4,0,28]
                              for seed in range(13,17)]
              for i,h in enumerate(H) for s in (-1,1)}
        g=gradient({k:rows for k in REGIMES},bootstrap=12)["balanced_win"]
        self.assertGreater(g["raw"][0],0.)
        np.testing.assert_allclose(g["raw"][1:],np.zeros(6),atol=1e-11)
        self.assertAlmostEqual(g["direction"][0],1.)
        self.assertEqual(len(proposals(self.control,{"balanced_win":g,"mixed_win":g,"primary_shaped":g})),4)

    def test_scoped_weights_legal_and_finish_invariant(self):
        alt=config(self.control,[.31]*len(AXES))
        self.assertNotEqual(alt["parameters"],self.control["parameters"])
        self.assertNotEqual(alt["snake"],self.control["snake"])
        self.assertNotEqual(alt["monopoly"],self.control["monopoly"])
        for k in ("architecture","commit_finish","winning_offer"):
            self.assertEqual(alt[k],self.control[k])
        self.assertEqual(config(self.control,[0.]*len(AXES)),self.control)
        with self.assertRaises(ValueError):config(self.control,[.34]*len(AXES))

    def test_wrong_same_board_pair_fails_before_gradient(self):
        rows={n:[[1 if n!="d0:+1" else 2,2,4,0,28]] for n,_ in population(self.control)}
        with self.assertRaises(ValueError):gradient({k:rows for k in REGIMES},bootstrap=3)

if __name__=="__main__":unittest.main()
