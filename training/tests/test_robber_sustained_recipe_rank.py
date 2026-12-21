import unittest

from simulator import Action
from train_robber_sustained_recipe_rank import shortlist, throughput


class RobberSustainedRecipeTests(unittest.TestCase):
    def test_renewable_recipe_uses_bottleneck_and_best_feasible_recipe(self):
        goals=((0,0,0,2,3),(1,1,1,1,0))
        self.assertEqual(throughput((7,0,9,9,3),goals),1)
        self.assertEqual(throughput((7,2,9,9,3),goals),2)
        self.assertEqual(throughput((7,2,9,9,3),()),0)

    def test_distinct_recipe_nomination_preserves_own_income(self):
        a,b,c,d=[Action("robber",(i,2)) for i in range(4)]
        natural=(a,24,13,5)
        gross=(b,19,13,5)
        better=(c,22,13,4.5)
        harmful=(d,18,12,0)
        rows=[natural,gross,better,harmful]
        self.assertEqual(shortlist(None,a,rows),(natural,gross,better))
        self.assertIsNone(shortlist(None,a,[natural,gross,harmful]))

    def test_no_distinct_output_when_both_preferences_choose_same_tile(self):
        a,b=[Action("robber",(i,2)) for i in range(2)]
        self.assertIsNone(shortlist(None,a,[(a,20,10,5),(b,10,10,4)]))
