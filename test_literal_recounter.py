import unittest

from planning_literal_recounter import quote_terms,settings
from simulator import Offer


class LiteralRecounterTests(unittest.TestCase):
    def setUp(self):
        self.give=(1,0,0,0,0)
        self.want=(0,0,0,1,0)
        self.orig=Offer(0,1,self.give,self.want)
        self.hand=(3,1,0,0,0)

    def test_three_card_ask_can_be_reduced_to_funded_two(self):
        q=Offer(1,0,self.want,(2,1,0,0,0))
        self.assertEqual(quote_terms(self.orig,q,self.hand,False),(self.give,))
        self.assertEqual(set(quote_terms(self.orig,q,self.hand,True)),{(2,0,0,0,0),(1,1,0,0,0)})
        self.assertEqual(quote_terms(self.orig,q,(1,1,0,0,0),True),((1,1,0,0,0),))

    def test_two_card_ask_allows_only_original_payment(self):
        q=Offer(1,0,self.want,(1,1,0,0,0))
        for mode in (True,False):
            self.assertEqual(quote_terms(self.orig,q,self.hand,mode),(self.give,))

    def test_incompatible_vendor_or_recipe_not_rewritten(self):
        rows=(Offer(2,0,self.want,(2,1,0,0,0)),
              Offer(1,0,(0,0,0,0,1),(2,1,0,0,0)),
              Offer(1,0,self.want,(0,2,1,0,0)))
        for q in rows:self.assertEqual(quote_terms(self.orig,q,self.hand,True),())

    def test_guardrail(self):
        self.assertEqual(settings({"concession":False,"floor":.12}),(False,.12))
        with self.assertRaises(ValueError):settings({"concession":True,"floor":float("nan")})
