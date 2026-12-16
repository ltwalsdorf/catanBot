from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from simulator import Action,COSTS,Game,Offer
from planning_trade_recipe_retention import best_gap_value,context,loss,settings

class RetentionTest(TestCase):
    def test_recipe_identity_changes_discard_consequence(self):
        h=(1,1,1,2,3)
        city=((COSTS["city"],1.),)
        settle=((COSTS["settlement"],1.),)
        self.assertEqual(best_gap_value(h,city,8),1.)
        self.assertEqual(best_gap_value(h,city,4),.25)
        self.assertEqual(best_gap_value(h,settle,4),1.)
        hist=(((0,)*5,30),)
        self.assertAlmostEqual(loss(h,1,hist,city),.125)
        self.assertEqual(loss(h,1,hist,settle),0.)

    def test_income_can_cross_eight_before_first_seven(self):
        h=(1,0,1,2,3)
        goal=((COSTS["city"],1.),)
        self.assertEqual(loss(h,1,(((1,0,0,0,0),30),),goal),0.)
        self.assertGreater(loss(h,2,(((1,0,0,0,0),30),),goal),0.)

    def test_legal_plus_one_offer_at_seven_activates_the_overlay_context(self):
        g=Game(101)
        g.buildings[0]=(1,1)
        v=replace(g.view(seat=1),phase="main",hand=(1,1,0,2,3),
                  offer=Offer(0,1,(0,0,2,0,0),(1,0,0,0,0)),
                  actions=(Action("accept"),Action("reject")))
        bot=SimpleNamespace(last_certificate=False,last_winning_quote=False,own_value=lambda *x:.5)
        r=context(bot,v,Action("accept"),False)
        self.assertIsNotNone(r)
        self.assertEqual(r[0],Action("reject"))
        self.assertGreater(r[2],0.)
        self.assertGreater(r[3],0.)
        self.assertIsNone(context(bot,v,Action("accept"),True))

    def test_weights_are_numeric_and_bounded(self):
        self.assertEqual(settings({"recipe":True,"weight":0}),(True,0))
        with self.assertRaises(ValueError):settings({"recipe":0,"weight":3})
