from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from simulator import Action, Offer
from train_joint_literal_trade_reply import menu


class LiteralTradeReplyTest(TestCase):
    def test_menu_keeps_exact_payable_counter_and_two_legal_replies(self):
        ore=(0,0,0,0,1)
        wood=(1,0,0,0,0)
        counter=Action("counter",(1,wood,ore))
        v=SimpleNamespace(phase="main",offer=Offer(1,0,ore,wood),seat=0,
                          scores=(4,6,3,4),turn=27,actions=(Action("counter"),Action("accept"),Action("reject")),
                          hand=wood, hand_sizes=(1,4,2,3),board=None,buildings=None,robber=None)
        with patch("train_joint_literal_trade_reply.production",return_value=None), \
             patch("train_joint_literal_trade_reply.detailed",return_value=(0,)*13):
            out=menu(None,v,counter,2,{})
            self.assertEqual(out["leading:early"]["actions"],
                             [["counter",[1,list(wood),list(ore)]],["accept",[]],["reject",[]]])
            self.assertEqual(len(out["leading:early"]["x"][0]),30)
            self.assertEqual(menu(None,v,counter,2,out),{})
            self.assertEqual(menu(None,v,Action("counter",(1,ore,wood)),2,{}),{})
            v.actions=(Action("counter"),Action("reject"))
            self.assertEqual(menu(None,v,counter,2,{}),{})
