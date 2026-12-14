from dataclasses import replace
from pathlib import Path
import json
from unittest import TestCase
from unittest.mock import patch
from planning_lap_intent import ARCH,END,credit,pick,policy,settings
from simulator import Action,Game


class IntentTests(TestCase):
    def setUp(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        self.bot=policy(1,0,{**cfg,"architecture":ARCH,"lap_intent":{"mode":"persistent","weight":2.7,"margin":.095}})
        self.bot.last_winning_quote=()  # initialized by the live parent chooser
        self.target=Action("city",(12,))
        self.buy=Action("buy")
        self.bank=Action("bank",(1,4))
        self.v=replace(Game(84).view(),turn=12,phase="main",hand=(0,4,1,2,2),actions=(self.buy,self.bank,END))

    def test_intent_can_replace_spending_with_funding(self):
        with patch.object(self.bot,"score",side_effect=lambda v,a: .12 if a==self.buy else 0.):
            self.assertEqual(pick(self.bot,self.v,self.buy,self.target),self.bank)
        self.assertEqual(credit(self.v,self.bank,self.target),1.)
        self.assertLess(credit(self.v,self.buy,self.target),credit(self.v,END,self.target))

    def test_do_not_swap_funded_points_for_nonpoints(self):
        a=Action("settlement",(10,))
        v=replace(self.v,actions=(a,self.bank,END))
        self.assertEqual(pick(self.bot,v,a,self.target),a)

    @patch("planning_lap_intent.WinningOfferBot.choose",return_value=END)
    def test_lap_survives_but_blocked_target_is_replaced(self,_):
        b=Action("city",(13,))
        self.bot.lap=(8,self.target,1)
        with patch("planning_lap_intent.legal_targets",return_value=(self.target,b)),             patch("planning_lap_intent.plan",return_value=b),             patch("planning_lap_intent.pick",return_value=END):
            self.bot.choose(self.v)
            self.assertEqual(self.bot.intent_info[-1],self.target)
            self.assertEqual(self.bot.intent_info[2],self.target)
        self.bot.lap=(8,self.target,1)
        with patch("planning_lap_intent.legal_targets",return_value=(b,)),             patch("planning_lap_intent.plan",return_value=b),             patch("planning_lap_intent.pick",return_value=END):
            self.bot.choose(self.v)
            self.assertIsNone(self.bot.intent_info[-1])
            self.assertEqual(self.bot.intent_info[2],b)

    @patch("planning_lap_intent.WinningOfferBot.choose",return_value=END)
    def test_snapshot_does_not_use_preceding_lap(self,_):
        self.bot.intent=("snapshot",2.7,.095)
        b=Action("city",(13,))
        self.bot.lap=(8,self.target,1)
        with patch("planning_lap_intent.legal_targets",return_value=(self.target,b)),             patch("planning_lap_intent.plan",return_value=b),             patch("planning_lap_intent.pick",return_value=END):
            self.bot.choose(self.v)
            self.assertEqual(self.bot.intent_info[2],b)

    def test_bad_settings(self):
        with self.assertRaises(ValueError):settings({"mode":"snapshot","weight":True,"margin":.1})
