import unittest

from planning_market_turnover import Turnover,settings
from simulator import Event,Offer


class MarketTurnoverTests(unittest.TestCase):
    def setUp(self):
        self.m=Turnover(0)
        self.other=Offer(1,2,(1,0,0,0,0),(0,1,0,0,0))

    def test_minimum_evidence_and_only_confirmations(self):
        self.m.observe([Event("offer",(self.other,))]*3)
        self.assertIsNone(self.m.depression())
        self.m.observe([Event("offer",(self.other,))])
        low=self.m.depression()
        self.m.observe([Event("accept",(2,))])
        self.assertEqual(self.m.depression(),low)
        self.m.observe([Event("trade",(self.other,))]*2)
        self.assertLess(self.m.depression(),low)

    def test_own_or_private_market_observations_not_counted(self):
        own=Offer(0,1,(1,0,0,0,0),(0,1,0,0,0))
        self.m.observe([Event("offer",(own,)),Event("offer",(self.other,),(0,))]*10)
        self.assertIsNone(self.m.depression())

    def test_history_expires(self):
        self.m.observe([Event("offer",(self.other,))]*8)
        self.assertIsNotNone(self.m.depression())
        self.m.observe([Event("turn",(1,))]*31)
        self.assertIsNone(self.m.depression())
        self.assertFalse(self.m.rows)

    def test_invalid_weight(self):
        with self.assertRaises(ValueError):settings({"history":True,"weight":float("inf")})
