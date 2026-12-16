from unittest import TestCase
from planning_stock_projects import ROLLS,configure,horizon,projection,ready

class StockProjectTests(TestCase):
    def test_competing_claims_suppress_both_even_with_one_card_left(self):
        table=tuple(tuple([claim]*11) for claim in ((1,1,0,0),(0,0,0,0),(0,0,0,0),(0,0,0,0),(0,0,0,0)))
        on,rest=projection(table,(1,19,19,19,19),0,0,True)
        off,_=projection(table,(1,19,19,19,19),0,0,False)
        self.assertEqual((on[0],rest[0],off[0]),(0,1,1))

    def test_joint_two_roll_bank_stock_is_carried_forward(self):
        table=tuple(tuple([claim]*11) for claim in ((1,0,0,0),(0,0,0,0),(0,0,0,0),(0,0,0,0),(0,0,0,0)))
        h=(0,0,0,0,0);bank=(1,0,0,0,0);goals=(((2,0,0,0,0),1.),)
        rate=(4,)*5
        finite=horizon(table,bank,h,goals,rate,0,True)
        unlimited=horizon(table,bank,h,goals,rate,0,False)
        self.assertGreater(unlimited,finite+0.2)
        self.assertAlmostEqual(sum(w for _,w in ROLLS),1.)

    def test_maritime_conversion_requires_spare_payment_and_available_target(self):
        goals=(((1,1,0,0,0),1.),)
        self.assertEqual(ready((0,3,0,0,0),(1,)*5,goals,(2,)*5),.86)
        self.assertLess(ready((0,3,0,0,0),(0,)*5,goals,(2,)*5),.86)
        self.assertLess(ready((0,2,0,0,0),(1,)*5,goals,(2,)*5),.86)

    def test_bad_config_rejected(self):
        with self.assertRaises(ValueError):configure(dict(finite=True,scale=7.1,floor=.06))
