import unittest

import numpy as np
import training
from fit_premium_terminal import examples, fit, predict, summarize


class PremiumTerminalHeadTests(unittest.TestCase):
    def test_measured_acceptance_is_not_a_feature(self):
        p=[(1,1,1,1,1,2,34)]*8
        a=[(0,0,0,0,0,0,36)]*8
        arms={"premium":dict(labels=p),"incumbent":dict(labels=a,action=["accept",[]]),"reject":dict(labels=a)}
        menu=dict(arms=arms,anchor_reject=False,probability=.4,features=[2,5,4,.3,.2,.1,.2,4,3,15,1])
        row=dict(seed=1,seat=0,strict=False,menu=menu)
        original=examples([row])[0]
        arms["premium"]["labels"]=[(1,0,0,0,0,0,30)]*8
        updated=examples([row])[0]
        self.assertEqual(original["features"],updated["features"])
        np.testing.assert_array_equal(original["tapes"],updated["tapes"])
        menu["anchor_reject"]=True
        self.assertEqual(examples([row]),[])

    def test_gate_rejects_one_negative_comparator(self):
        rows=[dict(seed=0,features=[.3]*7,tapes=np.ones((8,2)))]
        self.assertEqual(summarize(rows,np.array([[.03,-.01]]))["edits"],0)
        self.assertEqual(summarize(rows,np.array([[.03,.03]]))["edits"],1)
        model=fit(rows,"closure_only")
        np.testing.assert_array_equal(predict(rows,model,"closure_only"),[[1.,1.]])
