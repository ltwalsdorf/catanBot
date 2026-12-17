from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from simulator import Action
from planning_move_rank_stratified import menu,target_available,NAMES
from planning_action_value import FEATURES


class StratifiedRankTests(TestCase):
    def test_city_and_settlement_survive_raw_score_gap(self):
        city,settle,buy,end=Action("city",(1,)),Action("settlement",(3,)),Action("buy"),Action("end")
        v=SimpleNamespace(phase="main",scores=(4,4,2,6),seat=0,offer=None,
                          hand=(1,2,3,1,4),actions=(city,settle,buy,end))
        bot=SimpleNamespace(score=lambda v,a:{"city":23,"settlement":21,"buy":1,"end":0}[a.kind])
        with (patch("planning_move_rank_stratified.context",return_value=None),
              patch("planning_move_rank_stratified.features",return_value=(0.,)*len(FEATURES))):
            self.assertEqual([a for a,_ in menu(bot,v,city,False)],[city,settle,buy,end])
            self.assertEqual([a for a,_ in menu(bot,v,buy,False)],[buy,city,settle,end])
            self.assertTrue(all(len(x)==len(NAMES) for _,x in menu(bot,v,buy,False)))
        self.assertTrue(target_available(v,"city"))
        self.assertTrue(target_available(v,"settlement"))
        self.assertFalse(target_available(v,"economic"))

    def test_guaranteed_move_not_reordered(self):
        city,end=Action("city",(1,)),Action("end")
        v=SimpleNamespace(phase="main",scores=(4,4,2,6),seat=0,offer=None,
                          hand=(1,2,3,1,4),actions=(city,end))
        bot=SimpleNamespace(score=lambda v,a:1000 if a==city else 0)
        self.assertEqual(menu(bot,v,city,False),())
        self.assertEqual(menu(bot,v,end,False),())
