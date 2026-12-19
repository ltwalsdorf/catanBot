import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action,Offer
from train_multi_family_threat import focus,intervene


class MultiFamilyThreatTest(unittest.TestCase):
    def test_robber_requires_better_pressure_without_large_overall_sacrifice(self):
        a,b,c=[Action("robber",(i,1)) for i in range(3)]
        v=SimpleNamespace(phase="robber",scores=(6,8,7,4),actions=(a,b,c))
        scored={a:(15,4),b:(12,8),c:(10,20)}
        with patch("train_multi_family_threat.denial",side_effect=lambda _,m,p:scored[m]):
            self.assertEqual(intervene(v,a,1),b)

    def test_trade_denial_does_not_prevent_a_funded_purchase_or_point(self):
        a,rej=Action("accept"),Action("reject")
        offer=Offer(1,0,(0,0,0,1,0),(1,0,0,0,0))
        v=SimpleNamespace(phase="main",scores=(7,8,6,4),seat=0,offer=offer,actions=(a,rej),
                          hand=(1,0,1,0,1))
        self.assertEqual(intervene(v,a,1),a)
        v.hand=(1,0,0,0,0)
        self.assertEqual(intervene(v,a,1),rej)
        self.assertEqual(intervene(v,a,2),a)
        v.scores=(9,8,6,4)
        self.assertEqual(intervene(v,a,1),a)

    def test_priority_uses_visible_holdings_to_break_close_score(self):
        v=SimpleNamespace(seat=0,board=None,buildings=(),robber=0,scores=(7,8,8,6),
                          hand_sizes=(1,1,7,3),development_sizes=(0,0,1,0),knights_played=(0,)*4)
        with patch("train_multi_family_threat.production",return_value=[(0,)*5]*4):
            self.assertEqual(focus(v),2)
