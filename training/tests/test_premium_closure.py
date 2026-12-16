from unittest import TestCase
from planning_premium_closure import Closure,settings
from simulator import Event,Offer

GIVE=(1,0,0,0,0)
TAKE=(0,2,0,0,0)
O=Offer(1,2,GIVE,TAKE)

class ClosureTest(TestCase):
    def test_accept_or_counter_is_not_actual_transfer(self):
        s=Closure(0)
        s.observe([Event("offer",(O,)),Event("accept",(2,))])
        self.assertEqual(s.count[2,True],0)
        s.observe([Event("counter",(Offer(2,1,TAKE,GIVE),)),Event("trade",(O,))])
        self.assertEqual(s.count[2,True],1)
        self.assertEqual(s.closed[2,True],0)
        s.observe([Event("offer",(O,)),Event("trade",(O,))])
        self.assertEqual((s.count[2,True],s.closed[2,True]),(2,1))

    def test_our_own_quotes_are_excluded_and_recency_expires(self):
        s=Closure(0)
        mine=Offer(0,2,GIVE,TAKE)
        s.observe([Event("offer",(mine,)),Event("trade",(mine,))])
        self.assertEqual(s.count[2,True],0)
        for _ in range(4):s.observe([Event("offer",(O,)),Event("trade",(O,))])
        self.assertIsNotNone(s.ratio(2,True))
        self.assertIsNotNone(s.ratio(2,False))
        for i in range(25):s.observe([Event("turn",(i%4,))])
        self.assertIsNone(s.ratio(2,True))
        self.assertEqual(s.closed[2,True],4)

    def test_wrong_broadcast_recipient_not_credited(self):
        s=Closure(0)
        s.observe([Event("offer",(O,)),Event("trade",(Offer(1,3,GIVE,TAKE),))])
        self.assertEqual(s.count[2,True],1)
        self.assertFalse(s.closed[2,True] or s.closed[3,True])

    def test_invalid_config(self):
        with self.assertRaises(ValueError):settings({"recent":0,"weight":1.})
