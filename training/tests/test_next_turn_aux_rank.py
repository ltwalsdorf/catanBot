import unittest

import numpy as np
import training
import train_next_turn_aux_rank as t


class NextTurnAuxRankTest(unittest.TestCase):
    def test_label_is_signed_pair_with_absorbing_terminal(self):
        a,b=[1,20,None],[0,44,[1,0,1,0]]
        np.testing.assert_array_equal(t.target([[a,b]]),[-1,1,0,1,0])
        np.testing.assert_array_equal(t.target([[a,b],[b,a]]),[0]*5)

    def test_terminal_control_matches_single_response_ridge(self):
        rows=[{"position":{"x":[i,i%3],"outcomes":[[[0,20,[1,1,0,1]],[i%2,50,[0,1,1,0]]]]}}
              for i in range(6)]
        stripped=[{"position":{**r["position"],"extra":[],
                    "outcomes":[[z[:2] for z in pair] for pair in r["position"]["outcomes"]]}} for r in rows]
        np.testing.assert_allclose(t.fit(rows)["base"]["weights"],t.learner.fit(stripped)["base"]["weights"])
