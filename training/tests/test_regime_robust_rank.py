import unittest
from copy import deepcopy
import training
import train_regime_robust_rank as t
from train_shared_afterstate_rank import FEATURES,vector


class RegimeRobustTest(unittest.TestCase):
    def test_worst_case_uses_both_heads_without_using_test_regime(self):
        a={"x":[0]*len(FEATURES)}
        b=deepcopy(a)
        b["x"][FEATURES.index("incumbent_score_gap")]=1
        k=len(vector(b,a,True))
        i=t.t.BASE.index("incumbent_score_gap")
        p={"context":True,"scale":[1]*k,"weights":[0]*k,"margin":.035}
        s=[0]*k; s[i]=.12
        v=[0]*k; v[i]=.10
        m={"pooled":p,"shared":s,"residual":v}
        r={"position":{"actions":[a,b]},"strict":False}
        self.assertEqual(t.choices(r,m),(0,0,1,0))
        self.assertEqual(t.choices({**r,"strict":True},m),t.choices(r,m))
        v[i]=.01
        self.assertEqual(t.choices(r,m),(0,0,1,1))

    def test_diagnostic_gate_requires_repeatability_and_edits(self):
        half={"incumbent":2,"pooled":3,"joint_mean":3,"worst_regime":4}
        ok={"edits":{"worst_regime":6},"halves":[half,half],"board_bootstrap_95":{"worst_regime":[.01,.04]}}
        self.assertTrue(t.ready({"ordinary":ok,"strict":ok}))
        self.assertFalse(t.ready({"ordinary":ok,"strict":{**ok,"edits":{"worst_regime":5}}}))
