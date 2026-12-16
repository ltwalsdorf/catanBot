from collections import namedtuple
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from board import TILES
from planning_trade_wait_risk import case,configure,first_loss,income,select
from simulator import Action,Offer

class TestTradeWaitRisk(TestCase):
    def test_first_seven_only_and_production_can_push_hand_over(self):
        no_pay=((0,30),)
        self.assertEqual(first_loss(7,3,no_pay),0.)
        self.assertAlmostEqual(first_loss(8,3,no_pay),4*(1-(5/6)**3))
        self.assertAlmostEqual(first_loss(7,2,((0,25),(2,5))),5/36*4/6)
        self.assertAlmostEqual(first_loss(8,1,((0,25),(2,5))),4/6)

    def test_static_shortage(self):
        Board=namedtuple("Board","numbers resources")
        b=Board((6,)+(None,)*18,(1,)+(None,)*18)
        slots=[None]*54
        slots[TILES[0][0]]=(0,2)
        stock=(0,1,0,0,0)
        self.assertEqual(income(b,tuple(slots),stock,-1,0),((0,25),(1,5)))
        slots[TILES[0][1]]=(1,1)
        self.assertEqual(income(b,tuple(slots),stock,-1,0),((0,30),))

    def test_scope_only_live_offturn_receipts(self):
        accept=Action("accept");reject=Action("reject")
        v=SimpleNamespace(seat=1,turn=0,phase="main",scores=(5,5,5,5),
            offer=Offer(0,1,(2,0,0,0,0),(0,1,0,0,0)),actions=(accept,reject),
            hand=(0,3,3,1,0),board=None,buildings=(),bank=(),robber=1)
        bot=SimpleNamespace(last_certificate=False,last_winning_quote=False,own_value=lambda *a:.27)
        with patch("planning_trade_wait_risk.income",return_value=((0,30),)):
            info=case(bot,v,accept,False)
            self.assertEqual(select(accept,info,"forecast",.8),reject)
            self.assertEqual(select(accept,info,"forecast",0),accept)
            self.assertIsNone(case(bot,v,accept,True))
            bot.last_winning_quote=True
            self.assertIsNone(case(bot,v,accept,False))
            bot.last_winning_quote=False
            bot.last_certificate=True
            self.assertIsNone(case(bot,v,accept,False))
            bot.last_certificate=False;v.turn=1
            self.assertIsNone(case(bot,v,accept,False))
        with self.assertRaises(ValueError):configure(dict(mode="forecast",weight=True))
