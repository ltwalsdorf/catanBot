from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_purchase_choice import FEATURES,PurchaseChoiceBot,menu,configure
from planning_winning_offer import WinningOfferBot
from simulator import Action,Game,bundle


class PurchaseChoiceTests(unittest.TestCase):
    def config(self):
        return dict(early_weights=[0.]*len(FEATURES),win_weights=[0.]*len(FEATURES),mix=.4,floor=.02,stage="all")

    def test_compares_city_to_dev_purchase_not_to_ending(self):
        g=Game(24)
        g.buildings[0]=(0,1)
        a=Action("city",(0,))
        buy=Action("buy")
        v=replace(g.view(),turn=12,phase="main",scores=(3,3,3,3),hand=bundle([4,4,4,3,3,2]),actions=(a,buy,Action("end")))
        bot=SimpleNamespace(score=lambda *_:1)
        r=menu(bot,v,a)
        self.assertEqual([x[0] for x in r],[buy])
        self.assertEqual(len(r[0][1]),len(FEATURES))
        self.assertEqual(r[0][1][0],-1)
        self.assertEqual(r[0][1][2],1)
        self.assertEqual(menu(bot,v,Action("end")),())

    def test_configuration_and_certificate_guardrails(self):
        p=self.config()
        self.assertEqual(configure(p),p)
        with self.assertRaises(ValueError):configure({**p,"floor":float("inf")})
        with patch.object(WinningOfferBot,"__init__",return_value=None), patch.object(WinningOfferBot,"choose") as parent:
            b=PurchaseChoiceBot(offer=(3,.12),purchase=p)
            b.cert_queue=();b.last_winning_quote=()
            parent.return_value=Action("city",(0,))
            b.last_certificate=(parent.return_value,)
            self.assertEqual(b.choose(SimpleNamespace()),parent.return_value)
