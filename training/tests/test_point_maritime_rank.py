import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
from simulator import COSTS,Action
from test_coverage_first_rank import synthetic
from train_point_maritime_rank import BASE,FEATURES,compact,funding,gate,realize


class PointMaritimeTest(unittest.TestCase):
    def test_does_not_enter_another_legal_move_family(self):
        bot,v=object(),object()
        self.assertEqual(realize(bot,v,Action("end"),{},0),{})
        self.assertEqual(realize(bot,v,Action("city",(0,)),{"city>bank":{}},0),{})

    def test_gate_needs_both_predeclared_builds(self):
        f=synthetic("fit",{"city>bank":20})
        h=synthetic("hold",{"city>bank":20})
        _,s=gate({"fit":f,"hold":h})
        self.assertFalse(s)

    def test_funding_excludes_seven_and_exhausted_deck(self):
        node=SimpleNamespace(buildings=((0,1),),roads=(),hand=COSTS["buy"])
        view=SimpleNamespace(seat=0)
        with patch("train_point_maritime_rank.access",return_value=()),patch(
            "train_point_maritime_rank.rates",return_value=[(6,(0,)*5,()),(5,(0,)*5,())]):
            self.assertEqual(funding(view,node,0),[0,0,0])
            self.assertEqual(funding(view,node,1),[0,0,5/36])

    def test_compact_control_changes_features_only(self):
        inp=[{"position":{"x":list(range(len(FEATURES))),"turn":42,"rollouts":[1]},"strict":False}]
        out=compact(inp)
        self.assertEqual(out[0]["position"]["x"],list(range(len(BASE))))
        self.assertEqual(out[0]["position"]["rollouts"],[1])
        self.assertEqual(len(inp[0]["position"]["x"]),len(FEATURES))
