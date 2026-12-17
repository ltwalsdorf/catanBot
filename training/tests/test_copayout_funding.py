from unittest import TestCase
from planning_copayout_funding import funding, settings


class CopayoutTests(TestCase):
    def test_positive_and_negative_joint_funding(self):
        goals=(((1,1,0,0,0),1.),)
        hand=(0,0,0,0,0)
        together=(((1,1,0,0,0),18),(hand,18))
        separate=(((1,0,0,0,0),18),((0,1,0,0,0),18))
        self.assertEqual(funding(hand,goals,together,"joint"),.5)
        self.assertEqual(funding(hand,goals,separate,"joint"),0)
        for hist in (together,separate):
            self.assertEqual(funding(hand,goals,hist,"matched"),.25)

    def test_overlapping_recipes_take_best_not_sum(self):
        h=(0,0,0,0,0)
        h2=(1,1,0,0,0)
        goals=(((1,0,0,0,0),1.),((0,1,0,0,0),.5))
        self.assertEqual(funding(h,goals,((h2,36),),"joint"),1.)
        with self.assertRaises(ValueError):
            settings({"mode":"wrong"})
