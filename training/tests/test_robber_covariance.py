from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import patch
from unittest import TestCase

from board import TILES
from planning_robber_covariance import configure,inputs,menu,select,volatility
from simulator import Action

class TestRobberCovariance(TestCase):
    def test_shared_rolls_can_remove_or_increase_relative_volatility(self):
        first=tuple(int(i==4) for i in range(11))
        other=tuple(int(i==6) for i in range(11))
        self.assertEqual(volatility(first,first,"joint"),0)
        self.assertGreater(volatility(first,first,"independent"),0)
        self.assertGreater(volatility(first,other,"joint"),volatility(first,other,"independent"))
        self.assertAlmostEqual(volatility(first,other,"independent"),volatility(first,first,"independent"))

    def test_exact_public_bank_shortage(self):
        Board=namedtuple("Board","numbers resources")
        board=Board((6,)+(0,)*18,(0,)+(None,)*18)
        b=[None]*54; b[TILES[0][0]]=(0,2)
        bank=(1,4,4,4,4)
        self.assertEqual(inputs(board,tuple(b),bank,-1)[4][0][0],1)
        self.assertEqual(inputs(board,tuple(b),bank,0)[4][0][0],0)
        b[TILES[0][1]]=(1,1)
        self.assertEqual(inputs(board,tuple(b),bank,-1)[4][0][0],0)
        self.assertEqual(inputs(board,tuple(b),bank,-1)[4][1][0],0)

    def test_locked_proofs_and_bounds(self):
        a=Action("robber",(0,1));b=Action("robber",(4,1))
        bot=SimpleNamespace(last_certificate=False,last_winning_quote=False)
        v=SimpleNamespace(phase="robber",seat=0,scores=(4,4,3,3))
        self.assertEqual(menu(bot,v,a,False,"joint"),())
        self.assertEqual(menu(bot,v,a,True,"joint"),())
        bot.last_certificate=True
        self.assertEqual(menu(bot,v,a,False,"joint"),())
        self.assertEqual(select(a,((b,-1,1),),2),b)
        self.assertEqual(select(a,((b,-1,1),),0),a)
        for w in (True,7,float("inf")):
            with self.assertRaises(ValueError):configure({"mode":"joint","weight":w})


    def test_opportunity_never_changes_victim(self):
        a=Action("robber",(0,1)); same=Action("robber",(3,1)); other=Action("robber",(4,2))
        v=SimpleNamespace(phase="robber",seat=0,scores=(4,6,5,3),actions=(a,same,other),
            hand=(0,)*5,board=None,buildings=(),bank=(19,)*5)
        bot=SimpleNamespace(last_certificate=False,last_winning_quote=False,score=lambda v,b:1.)
        row=((0,)*5,)*4
        with patch("planning_robber_covariance.inputs",return_value=(row,)*11):
            self.assertEqual([x[0] for x in menu(bot,v,a,False,"joint")],[same])
            bot.last_winning_quote=True
            self.assertEqual(menu(bot,v,a,False,"joint"),())
