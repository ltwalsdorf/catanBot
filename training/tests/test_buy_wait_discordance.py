import unittest

import numpy as np

from train_buy_wait_discordance import fit, logistic, predictions


class BuyWaitDiscordanceTests(unittest.TestCase):
    def test_concordant_tapes_supply_no_direction_evidence(self):
        u=np.ones((2,1))
        b=logistic(u,np.array([1,0]),np.array([1,0]),np.array([.5,.5]))
        single=logistic(u[:1],np.array([1]),np.array([1]),np.array([.5]))
        np.testing.assert_allclose(b,single)

    def test_swap_changes_sign_and_preserves_discordance_probability(self):
        a=dict(row=dict(position=dict(x=[1,.5])),
               outcomes=[[[0],[1]],[[1],[1]],[[0],[1]],[[0],[0]]])
        b={**a,"outcomes":[[right,left] for left,right in a["outcomes"]]}
        p=predictions([a],fit([a]))
        q=predictions([a],fit([b]))
        self.assertGreater((p[1]*p[2])[0],0)
        np.testing.assert_allclose(p[1],q[1])
        np.testing.assert_allclose(p[2],-q[2])
        np.testing.assert_allclose(p[0],-q[0])
