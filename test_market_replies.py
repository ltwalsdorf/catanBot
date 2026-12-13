from unittest import TestCase
from simulator import Event,Offer,bundle
from planning_market_replies import ReplyBook,configure,price

G=bundle([0])
T=bundle([2,4])
S=bundle([3])
A=Offer(1,2,G,T)

class ReplyTests(TestCase):
    def test_only_confirmed_action_is_success(self):
        b=ReplyBook(0,1.,1.)
        b.observe([Event("offer",(A,)),Event("accept",(2,)),Event("cancel",(1,))])
        self.assertFalse(b.samples)
        b.observe([Event("offer",(A,)),Event("accept",(2,)),Event("trade",(A,))])
        self.assertEqual(b.samples[(2,1,None)],(1.,1.))

    def test_broadcast_counts_actual_actors_not_first_recipient(self):
        b=ReplyBook(0,1.,1.)
        b.observe([Event("offer",(A,)),Event("reject",(2,)),Event("reject",(3,))])
        self.assertEqual(b.samples[(2,1,None)],(0.,1.))
        self.assertEqual(b.samples[(3,1,None)],(0.,1.))
        self.assertNotIn((1,1,None),b.samples)

    def test_counter_is_a_new_quote_not_direct_success(self):
        b=ReplyBook(0,1.,1.)
        counter=Offer(2,1,S,G)
        b.observe([Event("offer",(A,)),Event("counter",(counter,)),Event("accept",(1,)),Event("trade",(counter,))])
        self.assertEqual(b.samples[(2,1,None)],(0.,.8))
        self.assertEqual(b.samples[(1,0,None)],(1.,1.))

    def test_substantial_same_price_evidence_beats_small_sample(self):
        b=ReplyBook(0,1.,1.)
        for i in range(6):
            b.sample(A,2,0,1)
            b.sample(A,3,1,1)
        self.assertGreater(b.offset(3,G,T,2,3),0)
        self.assertLess(b.offset(2,G,T,2,3),0)
        self.assertEqual(b.offset(3,G,S,7,3),0)

    def test_personal_weight_and_decay(self):
        b=ReplyBook(0,.9,2.)
        own=Offer(0,3,G,T)
        b.observe([Event("offer",(own,)),Event("trade",(own,))])
        self.assertEqual(b.samples[(3,1,None)],(2.,2.))
        b.observe([Event("turn",(s,)) for s in range(4)])
        self.assertAlmostEqual(b.samples[(3,1,None)][0],2*.9**4)

    def test_prices_and_config_schema(self):
        self.assertEqual(price(G,T),1)
        self.assertEqual(price(T,G),-1)
        settings=dict(strength=2,minimum=2,retention=1,alternatives=True,personal=2,levels=3)
        self.assertEqual(configure(settings)[-1],3)
        with self.assertRaises(ValueError):configure({**settings,"strength":float("nan")})
        with self.assertRaises(ValueError):configure({**settings,"levels":True})
