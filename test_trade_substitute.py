import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from planning_trade_substitute import ARCH,FEATURES,CONF,CANCEL,configure,menu,policy
from simulator import Action,Game,bundle

class TradeSubstituteTests(unittest.TestCase):
    def setUp(self):
        self.g=Game(32);g=self.g;g.phase="main";g.turn=8
        g.buildings[0]=(0,1)
        g.transfer(None,0,(1,0,0,2,3))
        g.transfer(None,1,(0,0,1,0,0))
        g.step(Action("offer",(1,bundle([0]),bundle([2]))))
        g.step(Action("accept"))
        self.bot=SimpleNamespace(last_certificate=(),last_winning_quote=(),beliefs=lambda q:{(0,0,1,0,0):1.})

    def test_cancel_and_confirm_both_keep_city(self):
        g=self.g
        x,cancel,confirm=menu(self.bot,g.view(),CONF)
        self.assertEqual(len(x),len(FEATURES))
        self.assertEqual(cancel,confirm)
        self.assertEqual(cancel,(Action("city",(0,)),))
        g.step(CANCEL);g.step(cancel[0]);g.check_invariants()
        self.assertEqual(g.buildings[0],(0,2))

    def test_no_stealing_win_search_or_premium(self):
        v=self.g.view()
        self.assertEqual(menu(self.bot,v,CONF,True),())
        self.bot.last_certificate=(CONF,)
        self.assertEqual(menu(self.bot,v,CONF),())
        self.bot.last_certificate=()
        from dataclasses import replace
        self.assertEqual(menu(self.bot,replace(v,offer=replace(v.offer,take=bundle([2,2]))),CONF),())

    def test_zero_head_matches_incumbent(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        c={"weights":[0.]*len(FEATURES),"floor":.08}
        a=policy(32,0,cfg)
        b=policy(32,0,{**cfg,"architecture":ARCH,"trade_substitute":c})
        self.assertEqual(a.choose(self.g.view()),b.choose(self.g.view()))
        c["weights"][0]=float("nan")
        with self.assertRaises(ValueError):configure(c)

if __name__=="__main__":unittest.main()
