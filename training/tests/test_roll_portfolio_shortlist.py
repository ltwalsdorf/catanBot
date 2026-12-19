from unittest import TestCase
from simulator import Action
from train_roll_portfolio_shortlist import lower_quartile,shortlist


class RollPortfolioTest(TestCase):
    def test_quantile_splits_a_dice_outcome_at_the_boundary(self):
        self.assertAlmostEqual(lower_quartile([(3,21),(0,2),(2,13)]),14/9)
        self.assertEqual(lower_quartile([(0,9),(3,27)]),0)

    def test_downside_candidate_is_distinct_from_equal_budget_score_runner(self):
        mean=(.1,Action("bank",(0,1)),(),(2.,.4))
        runner=(.4,Action("city",(2,)),(),(1.6,.3))
        hedge=(.2,Action("road",(8,)),(),(1.4,.9))
        self.assertEqual(shortlist([mean,runner,hedge]),(mean,runner,hedge))
        self.assertIsNone(shortlist([mean,runner,(.2,hedge[1],(),(1.4,.1))]))
