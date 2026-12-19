from types import SimpleNamespace
import unittest

from simulator import Action,Event,Offer
from train_premium_retry_protocol import proposal,resolution,retry_ok


class PremiumRetryProtocolTest(unittest.TestCase):
    def setUp(self):
        self.give=(0,1,0,0,0)
        self.take=(1,0,0,0,0)
        self.offer=Action("offer",(2,self.give,self.take))
        self.v=SimpleNamespace(phase="main",offer=None,scores=(6,5,7,6),seat=0,hand=self.give,
                               hand_sizes=(1,2,5,2),actions=(Action("offer"),Action("end")))

    def test_asks_for_an_extra_card_only_if_public_belief_supports_it(self):
        tracker=SimpleNamespace(afford_probability=lambda _,q: .24 if sum(q)==2 else .65)
        bot=SimpleNamespace(tracker=tracker)
        alt,_,_=proposal(bot,self.v,self.offer)
        self.assertEqual(alt,Action("offer",(2,self.give,(2,0,0,0,0))))
        tracker.afford_probability=lambda _,q:.02 if sum(q)==2 else .65
        self.assertIsNone(proposal(bot,self.v,self.offer))

    def test_credits_only_original_terms_and_does_not_ignore_counters(self):
        closed=Event("trade",(Offer(0,2,self.give,self.take),))
        self.assertEqual(resolution([closed],0,self.offer),"trade")
        self.assertEqual(resolution([Event("reject",(2,))],0,self.offer),"reject")
        self.assertEqual(resolution([Event("counter",(None,)),closed],0,self.offer),"abort")
        self.assertIsNone(resolution([Event("accept",(2,))],0,self.offer))

    def test_fallback_only_when_about_to_pass_and_still_payable(self):
        self.assertTrue(retry_ok(self.v,Action("end"),self.offer))
        self.assertFalse(retry_ok(self.v,Action("buy"),self.offer))
        self.v.hand=(0,)*5
        self.assertFalse(retry_ok(self.v,Action("end"),self.offer))
