import unittest

import training
import train_same_victim_recipe_forecast as t


class SameVictimRecipeForecastTest(unittest.TestCase):
    def test_condition_on_same_uniform_card_theft(self):
        z,m=t.posterior({(2,1,0,0,0):1.},True)
        self.assertEqual(m,1)
        self.assertEqual(dict(z),{(1,1,0,0,0):2/3,(2,0,0,0,0):1/3})

    def test_posterior_does_not_reduce_hand_for_other_victim(self):
        hand=(2,1,0,0,0)
        z,m=t.posterior({hand:.8},False)
        self.assertEqual(m,.8)
        self.assertEqual(dict(z),{hand:1.})

    def test_rank_target_changes_only_if_leader_builds_differ(self):
        n=len(t.FEATS)
        m={"arms":[{"x":[0.]*n},{"x":[1.]+[0.]*(n-1)},{"x":[-1.]+[0.]*(n-1)}]}
        r=dict(menu=m,outcomes=[[dict(win=0,leader_builds=0),
                                 dict(win=0,leader_builds=1),
                                 dict(win=0,leader_builds=0)]])
        self.assertTrue(all(x==0 for x in t.fit([r],0.)["coeff"]))
        self.assertTrue(any(x!=0 for x in t.fit([r],.12)["coeff"]))
