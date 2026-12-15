import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from planning_split_premium import policy
from planning_winning_offer import WinningOfferBot
from train_split_premium import build, ranks


class SplitPremiumTests(unittest.TestCase):
    def test_switch_applies_only_in_premium_generation(self):
        base=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg=build(base,("firm","market"))
        bot=policy(0,0,cfg)
        v=SimpleNamespace(seat=0,scores=(4,3,2,6))
        root=bot.premium
        records=[]
        def generate(self,*args):
            records.append(self.premium)
            yield (1.,(0,1,1,0,0))
        with patch.object(WinningOfferBot,"premium_options",generate):
            for proactive,expected in [(True,bot.open_profile),(False,bot.reply_profile)]:
                self.assertEqual(len(tuple(bot.premium_options(v,1,0,None,proactive))),1)
                self.assertEqual(records[-1],expected)
                self.assertIs(bot.premium,root)
            v.scores=(4,3,2,9)
            tuple(bot.premium_options(v,1,0,None,True))
            self.assertIs(records[-1],root)
        v.scores=(4,3,2,6)
        with patch.object(WinningOfferBot,"premium_options",side_effect=ValueError):
            with self.assertRaises(ValueError):
                tuple(bot.premium_options(v,1,0,None,False))
            self.assertIs(bot.premium,root)
        self.assertEqual(cfg["commit_finish"],base["commit_finish"])
        self.assertEqual(cfg["winning_offer"],base["winning_offer"])

    def test_only_crosses_beating_both_uniform_controls_qualify(self):
        def rows(w,unfinished=0):return [[1,w,4,unfinished,20],[2,w,4,0,20]]
        c={"incumbent":rows(1),"firm-firm":rows(1),"market-market":rows(1),
           "firm-market":rows(2),"market-firm":rows(1)}
        t={"mixed":c,"strict":dict(c)}
        self.assertTrue(ranks(t)["firm-market"]["eligible"])
        self.assertFalse(ranks(t)["market-firm"]["eligible"])
        t["mixed"]["market-market"]=rows(2)
        self.assertTrue(ranks(t)["firm-market"]["eligible"])
        t["strict"]["market-market"]=rows(2)
        self.assertFalse(ranks(t)["firm-market"]["eligible"])
