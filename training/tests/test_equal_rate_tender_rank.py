import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action,COSTS
from train_equal_rate_tender_rank import funded,matched,projected


class EqualRateTenderTests(unittest.TestCase):
    def test_same_rate_same_resource_only(self):
        a,b,c,d=[Action("bank",x) for x in ((0,2),(1,2),(3,2),(1,4))]
        v=SimpleNamespace(seat=0,buildings=(),board=SimpleNamespace(ports=()),actions=(a,b,c,d))
        with patch("train_equal_rate_tender_rank.bank_rate",side_effect=lambda p,q,s,r:3 if r==3 else 4):
            self.assertEqual(matched(v,a),(4,[b]))

    def test_live_goals_and_one_roll_any_do_not_double_count(self):
        self.assertEqual(funded(COSTS["city"],(False,False,False,False)),(False,)*4)
        s=SimpleNamespace(hand=(10,)*5)
        with patch("train_equal_rate_tender_rank.rates",return_value=[(36,(0,)*5,())]):
            self.assertEqual(projected(None,s,(True,False,False,True)),[1.,0.,0.,1.,1.])
