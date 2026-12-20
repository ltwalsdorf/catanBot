import unittest

from train_menu_lap_funding_rank import chance, independent, receipts


class MenuLapFundingTest(unittest.TestCase):
    def test_roll_mass_and_cap(self):
        t=receipts((0,)*5,[(20,(1,0,0,0,0)),(10,(0,)*5)],(1,0,0,0,0),4)
        self.assertEqual(sum(t.values()),30**4)
        self.assertEqual(t[(0,)*5],10**4)

    def test_identical_marginals_but_covariation_changes_paid_recipe(self):
        t={(0,0,0,0,0):15,(1,1,0,0,0):15}
        r=((1,1,0,0,0),None,None)
        self.assertEqual(chance(t,r)[0],.5)
        self.assertEqual(chance(independent(t),r)[0],.25)
        for one in ((1,0,0,0,0),(0,1,0,0,0)):
            self.assertEqual(chance(t,(one,None,None)),chance(independent(t),(one,None,None)))

    def test_two_projects_do_not_share_the_same_card(self):
        x=(1,0,0,0,0)
        p=chance({x:2,(2,0,0,0,0):1},(x,None,x))
        self.assertEqual(p[:4],[1.,0.,1.,1.])
        self.assertAlmostEqual(p[5],1/3)
