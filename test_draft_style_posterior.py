from random import Random
import unittest
from board import Board
from planning_snake import ALL,BLOCK,board_features,proxy_order
from planning_draft_style_posterior import belief,first_likelihood,forecast,settings,UNIFORM


class StylePosteriorTest(unittest.TestCase):
    def setUp(self):
        self.p=board_features(Board.generate(Random(17)))

    def test_rank_likelihood_mass_and_no_zero(self):
        for t in range(3):
            q=[first_likelihood(self.p,ALL,j,t) for j in range(len(BLOCK))]
            self.assertAlmostEqual(sum(q),1.)
            self.assertGreater(min(q),0.)

    def test_only_observed_seat_changes_from_uniform(self):
        top=proxy_order(self.p,None,1)[0]
        b=belief(self.p,[(2,top)],True)
        self.assertTrue(all(b[i]==UNIFORM for i in (0,1,3)))
        self.assertAlmostEqual(sum(b[2]),1.)
        self.assertTrue(all(p>0 for p in b[2]))
        self.assertEqual(belief(self.p,[(2,top)],False),[UNIFORM]*4)

    def test_forecast_cannot_reopen_board_positions(self):
        allowed=ALL&~BLOCK[5]
        f=forecast(self.p,allowed,[5,None,None,None],[3,2,1,3,2],(0,0,1,2))
        self.assertEqual(f&allowed,f)
        self.assertLess(f.bit_count(),allowed.bit_count())

    def test_checkpoint_bounds(self):
        for p in ({"posterior":1,"weight":2},{"posterior":True,"weight":float("nan")}):
            with self.assertRaises(ValueError):
                settings(p)
