import unittest
from unittest.mock import patch
from types import SimpleNamespace
from simulator import Action
from fit_wide_economic_corpus import aggregate, select_nominee
from wide_economic_overlay import Once, predict

def comparison(h,m,a,b,edits=4):
    return dict(head=h,margin=m,pooled={s:dict(gain=g,tapes=100,edits=edits)
                                      for s,g in zip(("0","1"),(a,b))})

class WideSelectionTests(unittest.TestCase):
    def test_must_gain_in_both_markets_then_maximize_worst(self):
        self.assertIsNone(select_nominee([comparison("plain",.025,10,0)]))
        a=comparison("context",.025,6,3)
        b=comparison("plain",.025,4,4)
        self.assertEqual(select_nominee([a,b]),dict(head="plain",margin=.025))

    def test_ties_fewer_edits_plain_higher_margin(self):
        a=comparison("plain",.025,4,4,5)
        b=comparison("context",.04,4,4,3)
        c=comparison("plain",.04,4,4,3)
        d=comparison("plain",.06,4,4,3)
        self.assertEqual(select_nominee([a,b,c,d]),dict(head="plain",margin=.06))

    def test_threshold_and_once_guard(self):
        p=dict(x=[[0.,0.],[1.,0.]],context=[0.],actions=[["buy",[]],["end",[]]])
        m={"plain":{"scale":[1.,1.],"weights":[.05,0.]}}
        self.assertEqual(predict(p,m,"plain",.04),1)
        self.assertEqual(predict(p,m,"plain",.06),0)
        v=SimpleNamespace(seat=0,phase="main",scores=[5,4,4,4],turn=17,
                          actions=[Action("buy"),Action("end")])
        b=object()
        o=Once(m,{"head":"plain","margin":.04})
        with patch("wide_economic_overlay.locked",return_value=False),patch("wide_economic_overlay.menu",return_value=p):
            self.assertEqual(o.choose(b,v,Action("buy"),1,True),Action("buy"))
            self.assertEqual(o.choose(b,v,Action("buy"),2,False),Action("end"))
            self.assertEqual(o.choose(b,v,Action("buy"),3,False),Action("buy"))
            self.assertEqual(len(o.edits),1)

    def test_aggregate_preserves_signed_differences(self):
        def row(g): return {s:dict(gain=g,edits=2,transitions={"bank>end":1}) for s in ("0","1")}
        self.assertEqual(aggregate([row(-4),row(2)])["0"]["gain"],-2)
