import unittest

from planning_quote_staleness import RefusalBook
from simulator import Event,Offer,bundle

G,T=bundle([0]),bundle([1])
O=Offer(0,2,G,T)


class QuoteStalenessTests(unittest.TestCase):
    def test_relevant_gains_invalidate_not_unrelated_ones(self):
        b=RefusalBook()
        b.observe([Event("offer",(O,)),Event("reject",(2,))])
        self.assertEqual(b.penalty(2,0,G,T,"resource"),.5)
        self.assertEqual(b.penalty(1,0,G,T,"resource"),0.)
        self.assertEqual(b.penalty(2,1,G,T,"resource"),0.)
        self.assertLess(b.penalty(2,0,G,bundle([1,1]),"resource"),.5)
        self.assertEqual(b.penalty(2,0,bundle([0,0]),T,"resource"),0.)
        b.observe([Event("gain",(2,bundle([3]))),Event("gain",(3,T))])
        self.assertEqual(b.penalty(2,0,G,T,"resource"),.5)
        b.observe([Event("gain",(2,T))])
        self.assertLess(b.penalty(2,0,G,T,"resource"),.2)
        self.assertEqual(b.penalty(2,0,G,T,"clock"),.5)
        b.observe([Event("turn",(3,))]*17)
        self.assertEqual(b.penalty(2,0,G,T,"resource"),0.)

    def test_unknown_steal_and_counter_routing(self):
        b=RefusalBook()
        c=Offer(2,0,T,G)
        b.observe([Event("offer",(O,)),Event("counter",(c,)),Event("reject",(0,))])
        self.assertEqual(b.penalty(2,0,G,T,"resource"),0.)
        self.assertEqual(b.penalty(0,2,T,G,"resource"),.5)
        b.observe([Event("steal",(0,1))])
        self.assertLess(b.penalty(0,2,T,G,"resource"),.04)
        b.observe([Event("turn",(1,)),Event("reject",(1,))])
        self.assertEqual(b.penalty(1,2,T,G,"clock"),0.)
