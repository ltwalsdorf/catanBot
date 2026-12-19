import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_opening_economy_router import choose,fit,metrics,predict


class OpeningEconomyRouterTest(unittest.TestCase):
    def test_protect_funded_points_and_legal_turn_budget(self):
        road,end,city=Action("road",(0,)),Action("end"),Action("city",(0,))
        v=SimpleNamespace(phase="main",offer=None,seat=0,turn=10,scores=(3,4,5,3),
                          actions=(road,end,city))
        bot=SimpleNamespace(score=lambda _,a:0)
        self.assertEqual(choose(bot,v,road,"city"),road)
        v.actions=(road,end)
        with patch("train_opening_economy_router.initial",return_value=0), patch(
                "train_opening_economy_router.pay",return_value=2), patch(
                "train_opening_economy_router.goal_gap",side_effect=lambda _,z,k:z):
            self.assertEqual(choose(bot,v,road,"city"),end)
            v.turn=28
            self.assertEqual(choose(bot,v,road,"city"),road)

    def test_router_trains_only_from_terminal_outcome_differences(self):
        low=[1,1,*([0]*9)]
        high=[1,-1,*([0]*9)]
        rows=[dict(strict=b,x=x,outcomes=y) for b in (False,True) for x,y in (
              (low,[[0,0,45],[1,1,44],[0,0,45]]),(high,[[0,0,45],[0,0,45],[1,1,46]]))]*30
        m=fit(rows)
        self.assertEqual((predict(low,m),predict(high,m)),(1,2))
        out=metrics(rows,m)["0"]
        self.assertEqual((out["router"],out["constant"],out["router_edited_games"]),(60,30,60))
