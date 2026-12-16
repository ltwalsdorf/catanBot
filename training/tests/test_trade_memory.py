from types import SimpleNamespace as NS
from unittest import TestCase
from planning_trade_memory import QuoteBook,features,prob,read,FIELDS
from simulator import Offer,bundle

def e(kind,*data):return NS(kind=kind,data=data)

class TradeMemoryTests(TestCase):
    def test_broadcast_response_belongs_to_actual_seat(self):
        b=QuoteBook();g,t=bundle([0]),bundle([1])
        b.observe([e("offer",Offer(0,1,g,t)),e("reject",1),e("accept",3),e("cancel",0)])
        self.assertEqual([len(x) for x in b.rows],[0,1,0,1])
        self.assertLess(b.evidence(1,0,g,t)[4],0)
        self.assertGreater(b.evidence(3,0,g,t)[4],0)
        self.assertIsNone(b.open)

    def test_counter_is_not_acceptance(self):
        b=QuoteBook();g,t=bundle([0]),bundle([1])
        b.observe([e("offer",Offer(0,1,g,t)),e("counter",Offer(1,0,t,g)),e("accept",0)])
        self.assertFalse(b.rows[1][0][-1])
        self.assertTrue(b.rows[0][0][-1])

    def test_directional_terms_evidence_is_not_generic_price(self):
        b=QuoteBook();g,t=bundle([0]),bundle([1])
        b.observe([e("offer",Offer(0,1,g,t)),e("accept",1),e("trade",Offer(0,1,g,t))])
        same=b.evidence(1,0,g,t);other=b.evidence(1,0,bundle([2]),t)
        self.assertEqual(same[:4],other[:4])
        self.assertGreater(same[6],0.);self.assertEqual(other[6],0.)
        self.assertGreater(b.evidence(1,0,bundle([0,0]),t)[6],0.)
        self.assertEqual(b.evidence(1,0,g,bundle([1,1]))[6],0.)
        b.observe([e("turn")]*25)
        self.assertFalse(any(b.evidence(1,0,g,t)))

    def test_private_opponent_hand_not_required(self):
        v=NS(seat=0,hand_sizes=(3,4,5,6),scores=(2,3,4,5))
        x=features(QuoteBook(),v,1,bundle([0]),bundle([1]),{bundle([1,2,2,2]):.4})
        self.assertEqual(x[4],.4)
        self.assertEqual(len(x),len(FIELDS))

    def test_validation(self):
        with self.assertRaises(ValueError):read(dict(weights=[0.]*len(FIELDS),generic=[0.],scale=1.))
        self.assertEqual(prob([0.],[1.]),.5)
