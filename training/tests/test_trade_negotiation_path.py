from simulator import Event,Offer,bundle
import train_trade_negotiation_path as job
import unittest


class TradeNegotiationPathTest(unittest.TestCase):
    def test_retargeted_live_broadcast_is_not_prior_price_evidence(self):
        prior=Offer(1,2,bundle([0]),bundle([2]))
        live=Offer(1,3,prior.give,prior.take)
        events=[Event("roll",(1,6)),Event("offer",(prior,)),Event("reject",(2,))]
        f=job.route_features(events,live)
        self.assertEqual(f[:5],[0.]*5)
        self.assertEqual(f[5:8],[1/3,1/5,0])

    def test_previous_turn_does_not_set_the_premium(self):
        live=Offer(1,3,bundle([0]),bundle([2]))
        old=Offer(1,0,bundle([0,0,0]),live.take)
        events=[Event("offer",(old,)),Event("roll",(1,6)),Event("offer",(live,))]
        self.assertEqual(job.route_features(events,live),[0.]*10)

    def test_same_request_earlier_in_turn_keeps_observed_price(self):
        live=Offer(1,3,bundle([0]),bundle([2]))
        old=Offer(1,0,bundle([0,0]),live.take)
        f=job.route_features([Event("roll",(1,8)),Event("offer",(old,)),Event("offer",(live,))],live)
        self.assertEqual(f[:5],[.2,.2,0.,.2,.2])
