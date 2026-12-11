from types import SimpleNamespace
import unittest
from unittest.mock import patch
from planning_trade_followthrough import FEATURES,FollowthroughBot,load_follow,public_features
from simulator import COSTS,Action,Offer,bundle


class FollowthroughTest(unittest.TestCase):
    def test_own_finish_and_rival_risk_use_only_public_beliefs(self):
        city=COSTS["city"]
        give,take=bundle([0]),bundle([4])
        my=tuple(x+y-z for x,y,z in zip(city,give,take))
        their=tuple(x-y+z for x,y,z in zip(COSTS["settlement"],give,take))
        quote=Offer(0,1,give,bundle([4,4]))
        v=SimpleNamespace(hand=my,seat=0,scores=(9,8,5,4),development_remaining=0)
        b=SimpleNamespace(beliefs=lambda _: {their:.4,(0,0,0,0,0):.6})
        with patch("planning_trade_followthrough.targets",side_effect=lambda _,s:("city",) if s==0 else ("settlement",)):
            x=public_features(b,v,.7,Action("offer",(1,give,take)),quote)
        f=dict(zip(FEATURES,x))
        self.assertEqual(f["affordability"],.4)
        self.assertEqual(f["own_finish"],.4)
        self.assertEqual(f["own_development_purchase"],0)
        self.assertEqual(f["rival_point_build"],.4)
        self.assertAlmostEqual(f["rival_finish"],.18)

    def test_learned_offer_has_hard_floor_and_cannot_override_fresh_offer(self):
        b=FollowthroughBot.__new__(FollowthroughBot)
        b.retry_context=True
        b.follow_weights=(1.,)+(0.,)*(len(FEATURES)-1)
        b.follow_gain=2
        b.follow_floor=.1
        positive=Action("offer",(1,bundle([0]),bundle([2])))
        negative=Action("offer",(1,bundle([0]),bundle([3])))
        with patch("planning_trade_followthrough.retry_options",return_value=[(.5,positive,(.2,)),(.4,negative,(-.05,))]):
            self.assertEqual(list(b.offers(None)),[(.9,positive)])
        b.retry_context=False
        with patch("planning_trade_retry.RetryBot.offers",return_value=[(.7,negative)]):
            self.assertEqual(list(b.offers(None)),[(.7,negative)])

    def test_load_checks_blank_and_nonfinite(self):
        self.assertEqual(load_follow({"weights":[0.]*len(FEATURES),"gain":0.,"floor":0.})[1],0)
        for invalid in ([0]*(len(FEATURES)-1),[float("inf")]*len(FEATURES)):
            with self.assertRaises(ValueError):load_follow({"weights":invalid,"gain":1.,"floor":0.})

if __name__=="__main__":unittest.main()
