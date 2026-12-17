from unittest import TestCase

import numpy as np
from fit_move_rank_replicated import fit,tape_pairs


def row(invert=False,n=16):
    a={"action":["end",[]],"features":[0,1],"tapes":[[0,2,0,80]]*n}
    b={"action":["city",[1]],"features":[1,1],"tapes":[[int(not invert),3,int(invert)*3,80]]*n}
    return {"target":"economic","position":{"actions":[a,b]}}


class ReplicatedMoveRankTests(TestCase):
    def test_tape_heads_keep_terminal_and_short_distinct(self):
        _,y,mass=list(tape_pairs([row(True)]))[0]
        self.assertTrue(np.all(y[:,0]==0.))
        self.assertTrue(np.all(y[:,1]==3.))
        self.assertEqual(mass,1.)

    def test_held_tape_outputs_do_not_change_either_head(self):
        a=fit([row(),row(n=8)],[row()])
        b=fit([row(),row(n=8)],[row(True)])
        for key in ("coefficients","terminal_coefficients","short_coefficients"):
            self.assertEqual(a[key],b[key])
        self.assertNotEqual(a["held_error"],b["held_error"])
        self.assertEqual(a["held_choice_outcomes"]["owned_economy"]["tape_halves"],[1.,1.])
