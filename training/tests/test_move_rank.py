import numpy as np
from unittest import TestCase
from fit_move_rank import arrays, fit


def row(fold,offset,reverse=False):
    def a(x):
        return {"action":["end" if x==0 else "road",[]],"features":[x,offset],
                "tapes":[[int(bool(x)!=reverse),0,0,100]]*8}
    return {"fold":fold,"target":"economic","position":{"actions":[a(0.),a(1.)]}}


class MoveRankTests(TestCase):
    def test_common_position_features_cancel(self):
        x,y,w=arrays([row("fit",5)])
        self.assertTrue(np.array_equal(x,np.array([[1.,0.]])))
        self.assertEqual((y[0],w[0]),(1.,1.))

    def test_held_labels_do_not_affect_model(self):
        a=fit([row("fit",2),row("hold",4)])
        b=fit([row("fit",2),row("hold",4,True)])
        self.assertEqual(a["coefficients"],b["coefficients"])
        self.assertNotEqual(a["held_error"],b["held_error"])
