from types import SimpleNamespace
import unittest

import numpy as np
from board import TILES
import train_second_site_robber_resilience as job


class SetupRiskTest(unittest.TestCase):
    def test_probabilities_and_no_income(self):
        self.assertAlmostEqual(float(job.PROB.sum()),1.)
        self.assertAlmostEqual(job.need(np.zeros((11,5)),np.zeros(5),job.ROAD_SETTLE),6.)

    def test_single_prod_tile_cannot_improve_funding_when_blocked(self):
        village=TILES[0][0]
        first=next(v for v in range(54) if v not in TILES[0])
        resources=(0,)+(None,)*18
        board=SimpleNamespace(resources=resources,numbers=(6,)+(0,)*18)
        nom,worst,features=job.funding(board,first,village,(0,)*5)
        self.assertGreater(worst,nom)
        self.assertAlmostEqual(features[7],.25)
        self.assertGreater(features[6],0)

    def test_alternate_role_feature_mask(self):
        r=dict(position={"x":[list(range(13))]*3})
        self.assertEqual(job.contrasts(r,False)[0].tolist(),[0,1,2,3,4,5,8,9,10,11,12])


if __name__=="__main__":
    unittest.main()
