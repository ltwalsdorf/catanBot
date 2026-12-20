import unittest

from train_offer_port_funding_rank import impact


class OfferPortFundingTest(unittest.TestCase):
    def test_extra_port_card_unlocks_missed_city(self):
        # Rival is short one grain and has a 2:1 lumber port.
        h=(1,0,0,1,3)
        bank=(19,19,19,19,19)
        rates=(2,4,4,4,4)
        self.assertEqual(impact([(h,1,0)],(1,0,0,0,0),bank,rates,("city",)),(0.,1.))
        self.assertEqual(impact([(h,1,0)],(0,0,0,1,0),bank,rates,("city",)),(1.,0.))

    def test_currently_available_port_route_is_not_new(self):
        h=(2,0,0,1,3)
        self.assertEqual(impact([(h,1,1)],(1,0,0,0,0),(19,)*5,(2,4,4,4,4),("city",)),(0.,0.))

    def test_posterior_mixture_weight_and_stock(self):
        h=(1,0,0,1,3)
        k=(0,0,0,1,3)
        rows=[(h,.7,0),(k,.3,0)]
        rates=(2,4,4,4,4)
        self.assertEqual(impact(rows,(1,0,0,0,0),(19,)*5,rates,("city",)),(0.,.7))
        self.assertEqual(impact(rows,(1,0,0,0,0),(19,19,19,0,19),rates,("city",)),(0.,0.))
