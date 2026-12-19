from types import SimpleNamespace
from unittest import TestCase

from simulator import Action, Event, Offer
from train_public_quote_recipient import Demand, WINDOW, proposal

GIVE=(1,0,0,0,0)
TAKE=(0,1,0,0,0)


class TestQuoteRecipient(TestCase):
    def test_quote_records_want_and_payment_for_author_only(self):
        d=Demand()
        offer=Offer(2,0,TAKE,GIVE)
        d.update([Event("offer",(offer,))])
        self.assertEqual(d.evidence(2,0,1),1)
        self.assertEqual(d.evidence(2,1,0),0)
        self.assertEqual(d.evidence(0,0,1),0)
        d.update([Event("turn",(1,))]*WINDOW)
        self.assertEqual(d.evidence(2,0,1),0)

    def test_private_and_passive_events_not_signals(self):
        d=Demand()
        q=Offer(3,0,TAKE,GIVE)
        d.update([Event("trade",(q,)),Event("offer",(q,),(0,))])
        self.assertEqual(d.evidence(3,0,1),0)
        d.update([Event("counter",(q,))])
        self.assertEqual(d.evidence(3,0,1),1)

    def test_static_and_history_distinguish_controls_and_protect_points(self):
        b=SimpleNamespace(tracker=SimpleNamespace(afford_probability=lambda p,_:(0,.8,.7,.5)[p]))
        v=SimpleNamespace(phase="main",offer=None,scores=(6,6,6,6),seat=0,hand_sizes=(3,4,4,4),actions=())
        a=Action("offer",(1,GIVE,TAKE))
        d=Demand()
        self.assertIsNone(proposal(b,v,a,d))
        d.update([Event("offer",(Offer(3,0,TAKE,GIVE),))])
        self.assertEqual(proposal(b,v,a,d)[:2],(2,3))
        d.update([Event("offer",(Offer(1,0,TAKE,GIVE),))])
        self.assertIsNone(proposal(b,v,a,d))
        d.update([Event("turn",(1,)),Event("offer",(Offer(3,0,TAKE,GIVE),))])
        v.actions=(Action("city",(4,)),)
        self.assertIsNone(proposal(b,v,a,d))
