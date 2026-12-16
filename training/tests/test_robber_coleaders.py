from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from random import Random

from audit_robber_coleaders import compare,fit,fund,leaders,outcome,subsample,tile_pair
from simulator import Action,COSTS

class TestRobberColeaders(TestCase):
    def test_all_public_score_ties_in_clockwise_order(self):
        v=SimpleNamespace(seat=2,scores=(6,5,6,6))
        self.assertEqual(leaders(v),(3,0))
        v.scores=(6,6,7,6)
        self.assertEqual(leaders(v),(3,0,1))

    def test_exact_readiness_in_own_static_receipt_model(self):
        h=(0,0,0,2,2); c=COSTS["city"]
        dist=(((0,0,0,0,0),30),((0,0,0,0,1),6))
        self.assertEqual(fund(h,0,c,None,dist),0.)
        self.assertAlmostEqual(fund(h,2,c,None,dist),1-(5/6)**2)
        self.assertEqual(fund(c,2,c,None,dist),1.)

    def test_censored_tapes_not_false_and_fit_is_directional(self):
        old={"ready":[0,0,0,None]}
        new={"ready":[0,0,1,0]}
        self.assertIsNone(outcome(old,(2,3),"ready"))
        self.assertIsNone(outcome({"ready":[0,0,1,None]},(2,3),"ready"))
        assert outcome(new,(2,3),"ready")==1
        row=dict(seed=1,leaders=(2,3),tapes=[({"ready":[0,0,0,0]},new),(old,new)],
            forecast=[dict(clockwise=.2,pooled=.3),dict(clockwise=.1,pooled=.6)])
        y=subsample([row],"ready")
        self.assertEqual(y[0][1],1)
        self.assertEqual(fit(y,"clockwise"),0)
        z=compare(y,{"clockwise":0.,"pooled":1.})
        self.assertLess(z["mse"]["pooled"],z["mse"]["zero"])

    def test_tile_pair_is_fixed_victim_and_within_legacy_margin(self):
        a,b,c,d=(Action("robber",x) for x in ((0,1),(1,1),(2,2),(3,1)))
        v=SimpleNamespace(scores=(5,6,6,4),actions=(a,b,c,d))
        bot=SimpleNamespace(score=lambda v,x:0 if x==d else 3)
        with patch("audit_robber_coleaders.forecast",return_value={}):
            self.assertEqual(tile_pair(v,bot,a,(1,2),Random(4))[0],b)
            self.assertEqual(tile_pair(v,bot,a,(1,),Random(4)),())
