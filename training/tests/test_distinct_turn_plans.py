import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
import train_distinct_turn_plans as t
from simulator import Action


class DistinctTurnPlanTest(unittest.TestCase):
    def setUp(self):
        self.end=Action("end")
        self.bank=Action("bank",(0,4))
        self.city=Action("city",(1,))
        self.v=SimpleNamespace(phase="main",offer=None,scores=(4,5,6,7),seat=0,board=None,robber=None)
    def test_removes_existing_incumbent_endpoint(self):
        raw=[("bank>point",self.bank,self.city,None)]
        with patch.object(t,"raw_plans",return_value=raw),patch.object(t,"deterministic_incumbent",
            return_value=[t.core.packed(self.city),t.core.packed(self.end)]),patch.object(t,"initial"),patch.object(t,"production",return_value=[(0,)*5]*4):
            p,e=t.capture(None,self.v,self.end,{},0)
        self.assertFalse(p)
        self.assertIn("dedup:bank>point",e)

    def test_rejects_random_or_locked_continuation(self):
        raw=[("bank>point",self.bank,self.city,None)]
        with patch.object(t,"raw_plans",return_value=raw),patch.object(t,"deterministic_incumbent",return_value=None):
            p,e=t.capture(None,self.v,self.end,{},0)
        self.assertFalse(p)
        self.assertIn("stochastic_or_locked",e)

    def test_no_closeout_change(self):
        self.v.scores=(4,9,6,7)
        with patch.object(t,"raw_plans") as possible:
            self.assertEqual(t.capture(None,self.v,self.end,{},0),({},()))
            possible.assert_not_called()
