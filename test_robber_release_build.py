from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from board import TOUCHES
from planning_robber_release_build import configure, exposure, income, menu, select
from simulator import Action

class TestRobberReleaseBuild(TestCase):
    def test_survival_weights(self):
        self.assertEqual(exposure(1),1)
        self.assertAlmostEqual(exposure(2),11/12)
        self.assertGreater(exposure(4),exposure(8))

    def test_recovery_only_for_original_block(self):
        # A site on the original robber adds exactly one pip-weighted resource
        # when it clears; the matched control forecasts no added payout.
        i=next(i for i,t in enumerate(TOUCHES) if 0 in t)
        v=SimpleNamespace(seat=0,hand=(3,2,3,3,3),bank=(6,6,6,6,6),
            robber=0,buildings=(),board=SimpleNamespace(resources=[0]+[None]*18,numbers=[6]+[0]*18))
        zero=tuple((0,0,0,0) for _ in range(11))
        with patch("planning_robber_release_build.claims",return_value=(zero,)*5):
            a=Action("city",(i,))
            self.assertEqual(income(v,a,"fixed"),0)
            self.assertAlmostEqual(income(v,a,"release"),(1-exposure(8))*5/6*.8125)

    def test_model_scope_and_choice(self):
        a=Action("city",(0,));b=Action("city",(1,))
        v=SimpleNamespace(seat=0,phase="main",offer=None,scores=(5,5,5,5),
            actions=(a,b),robber=TOUCHES[0][0])
        bot=SimpleNamespace(last_certificate=False,last_winning_quote=False,score=lambda w,x:10-(x==b))
        with patch("planning_robber_release_build.income",side_effect=lambda w,x,m:float(x==b)):
            rows=menu(bot,v,a,False,"release")
            self.assertEqual(select(a,rows,0),a)
            self.assertEqual(select(a,rows,2),b)
            self.assertEqual(menu(bot,v,a,True,"release"),())
            bot.last_winning_quote=True
            self.assertEqual(menu(bot,v,a,False,"release"),())
            bot.last_winning_quote=False;bot.last_certificate=True
            self.assertEqual(menu(bot,v,a,False,"release"),())
            bot.last_certificate=False;v.scores=(9,5,5,5)
            self.assertEqual(menu(bot,v,a,False,"release"),())
        for value in (True,float("nan"),9):
            with self.assertRaises(ValueError):configure({"mode":"release","weight":value})
