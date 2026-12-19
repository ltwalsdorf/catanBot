from types import SimpleNamespace
from unittest import TestCase
from simulator import Event, Offer
from train_completed_exchange_context import history


class CompletedExchangeTest(TestCase):
    def test_no_current_turn_stale_or_private_events(self):
        v=SimpleNamespace(turn=7,seat=3,scores=(5,5,6,4))
        zero=(0,)*5
        take=(1,0,0,0,0)
        trade=Event("bank_trade",(2,zero,take))
        events=[trade,*(Event("turn",(i,)) for i in (0,1,2,3)),trade,
                Event("bank_trade",(2,zero,take),(3,))]
        self.assertEqual(history(events,v),("quiet",[0.]*18))

    def test_completed_rival_terms_not_offers_or_focal_trades(self):
        v=SimpleNamespace(turn=7,seat=3,scores=(5,5,6,4))
        wood=(1,0,0,0,0)
        ore=(0,0,0,0,1)
        events=[Event("trade",(Offer(2,0,wood,ore),)),
                Event("trade",(Offer(2,3,wood,ore),)),
                Event("offer",(Offer(1,0,wood,ore),)),Event("turn",(3,))]
        context,h=history(events,v)
        self.assertEqual(context,"receipt")
        self.assertEqual(h[:3],[1/3,1/3,0.])
        self.assertEqual(h[3:8],[-1/3,0.,0.,0.,1/3])
        self.assertEqual(h[8:13],[1/3,0.,0.,0.,-1/3])
