import unittest

from simulator import Event,Offer,ZERO
from train_robber_recent_request import request


class RecentRequestTests(unittest.TestCase):
    def test_latest_single_wheat_or_ore_request(self):
        e=Event("offer",(Offer(1,0,ZERO,(0,0,0,1,0)),))
        self.assertEqual(request([e],1),3)
        self.assertIsNone(request([e],2))
        self.assertIsNone(request([e,Event("offer",(Offer(1,0,ZERO,(0,0,1,0,0)),))],1))

    def test_invalidation_uses_public_trade_build_or_roll(self):
        o=Offer(1,0,ZERO,(0,0,0,0,1))
        e=Event("offer",(o,))
        for x in (Event("trade",(o,)),Event("roll",(1,8)),Event("build",(1,"city",3,ZERO))):
            self.assertIsNone(request([e,x],1))
        self.assertEqual(request([e,Event("roll",(0,8))],1),4)
