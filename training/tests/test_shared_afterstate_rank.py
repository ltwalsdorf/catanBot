import unittest
from unittest.mock import patch
import numpy as np
import training
import train_shared_afterstate_rank as t


def action(kind,**params):
    missed=set(params)-set(t.FEATURES)
    if missed:
        raise ValueError(missed)
    params["action_"+kind]=1
    return {"move":[kind,[]],"x":[params.get(k,0) for k in t.FEATURES]}


def sample(a,b):
    return {"position":{"actions":[a,b],"band":"3-4"}}


class SharedAfterstateTest(unittest.TestCase):
    def test_contrasts_are_antisymmetric_and_source_context_interacts(self):
        a=action("buy",source_score=4,delta_cards=-3)
        b=action("end",source_score=4)
        x=np.array(t.vector(a,b,True))
        np.testing.assert_equal(x,-np.array(t.vector(b,a,True)))
        self.assertIn(-3,t.vector(a,b,True))
        self.assertLess(len(t.vector(a,b,False)),len(x))

    def test_policy_only_switches_above_frozen_margin(self):
        a=action("buy",source_score=3,delta_cards=-3)
        b=action("end",source_score=3)
        row=sample(a,b)
        model=t.fit([row],[{"outcomes":[[[0,90],[1,100]]]*4}],context=True)
        self.assertEqual(t.choose(row,model),1)
        self.assertEqual(t.choose(row,{**model,"margin":2}),0)

    def test_large_context_gap_never_qualifies_on_single_regime(self):
        gain={"context":5,"control":2,"incumbent":3}
        lose={"context":2,"control":2,"incumbent":3}
        def group(h):
            return {"edits":{"context":8},"halves":[gain,h],"board_bootstrap_95":{"context":[.001,.30]}}
        self.assertTrue(t.ready({"ordinary":group(gain),"strict":group(gain)}))
        self.assertFalse(t.ready({"ordinary":group(gain),"strict":group(lose)}))

    def test_selection_preserves_frozen_order_and_entire_menus(self):
        rows=[{"slot":str(j),"strict":k,"menu_sha256":str(i),"position":{"actions":[1,2,3]}}
              for i in range(3) for j in range(8) for k in (False,True)]
        with patch.object(t,"BUDGET",{"fit":2,"hold":1}):
            jobs=t.select({"fit":rows,"hold":rows})
        self.assertEqual(jobs["fit"],rows[:32])
        self.assertEqual(jobs["hold"],rows[:16])
