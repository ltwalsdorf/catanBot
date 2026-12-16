import json
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from simulator import Action,COSTS,Game,Offer
import planning_trade_rescue as p


class TradeRescueTests(TestCase):
    def setUp(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg.update(architecture=p.ARCH,trade_rescue=dict(scope="next",risk=.18,minimum_gain=.5,positive_only=False))
        self.bot=p.policy(10,1,cfg)
        self.bot.last_certificate=None
        self.bot.last_winning_quote=None
        self.v=replace(Game(109).view(),seat=1,turn=12,phase="main",
            hand=(2,1,0,1,0),scores=(3,4,3,4),
            offer=Offer(0,1,(0,0,1,0,0),(1,0,0,0,0)),
            actions=(p.ACCEPT,p.REJECT))
        self.site=Action("settlement",(12,))

    def evaluate(self,v=None,anchor=p.REJECT):
        with patch.object(p,"sites",side_effect=lambda v,s:(self.site,) if s==1 else ()),             patch.object(self.bot,"beliefs",return_value={(0,0,2,0,0):1.}),             patch.object(self.bot,"own_value",return_value=.1),             patch.object(self.bot,"score",return_value=1.):
            return p.proposal(self.bot,self.v if v is None else v,anchor)

    def test_next_seat_equal_terms_preserve_anchored_settlement(self):
        r=self.evaluate()
        self.assertEqual(r[:3],(p.ACCEPT,self.site,1))
        self.assertEqual(r[-1],0)
        self.assertFalse(self.evaluate(replace(self.v,seat=2)))

    def test_confirm_only_with_access_and_no_replacing_existing_counters(self):
        w=replace(self.v,turn=13,actions=(p.CONFIRM,p.CANCEL))
        self.assertEqual(self.evaluate(w,p.CANCEL)[:3],(p.CONFIRM,self.site,0))
        self.assertEqual(self.evaluate(anchor=Action("counter")),())

    def test_profit_arm_keeps_equal_terms_frozen(self):
        self.bot.rescue=("next",.18,.5,True)
        self.assertEqual(self.evaluate(),())

    def test_dont_gift_city_to_rival(self):
        # Give rival their missing wheat, rather than their excess sheep.
        w=replace(self.v,hand=(1,1,0,2,0),offer=Offer(0,1,(0,0,1,0,0),(0,0,0,1,0)))
        with patch.object(p,"sites",side_effect=lambda v,s:(self.site,) if s==1 else (Action("city",(3,)),)),             patch.object(self.bot,"beliefs",return_value={(0,0,1,1,3):1.}),             patch.object(self.bot,"own_value",return_value=.1),             patch.object(self.bot,"score",return_value=1.):
            self.assertEqual(p.proposal(self.bot,w,p.REJECT),())
        self.assertTrue(p.grants((0,0,1,1,3),(0,0,0,2,3),("city",)))

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            p.config(dict(scope="next",risk=True,minimum_gain=.5,positive_only=False))
