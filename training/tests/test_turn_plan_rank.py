import unittest
import numpy as np
import training
from fit_turn_plan_rank import examples, measure


class TurnPlanRankTests(unittest.TestCase):
    def test_first_only_has_to_be_distinct(self):
        macro=dict(win=1,near=2,second=["city",[4]])
        first=dict(win=0,near=-1,second=["bank",[1,2]])
        row=dict(seed=1,family="bank",position=dict(features=[.2],arms={
            "incumbent":dict(labels=[first]*8),"first_only":dict(labels=[macro]*8),
            "macro":dict(labels=[macro]*8)}))
        self.assertEqual(list(examples([row])),[])
        row["position"]["arms"]["first_only"]["labels"]=[first]*8
        e=list(examples([row]))
        self.assertEqual(len(e),1)
        np.testing.assert_array_equal(e[0][2][0],[1,1,3,3])
        self.assertEqual(measure(e,np.array([[.05,-.01,2.,2.]]))["edits"],0)

    def test_uses_two_separate_controls(self):
        data=np.array([[1,0,1,0]]*4+[[0,1,0,1]]*4)
        e=[(dict(seed=2,family="bank"),[.2],data)]
        r=measure(e)
        self.assertEqual(r["outcomes"],[.5,.5,.5,.5])
        self.assertEqual(r["halves"],[[1,0,1,0],[0,1,0,1]])
