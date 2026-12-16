"""Protect price, request, existing projects, and certified finishes."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_tender_option import ARCH, configure, menu, payment_options, policy
from simulator import Action, Game, bundle

ROOT=Path(__file__).resolve().parents[2]
SETTINGS=dict(floor=.01,closure=2.,focus=.3,scope="all")


class TenderOptionTests(unittest.TestCase):
    def test_payment_bundle_only_distinct_held_surplus(self):
        v=SimpleNamespace(hand=(2,1,2,3,0))
        give=bundle([0]);take=bundle([2,2,4])
        self.assertEqual(payment_options(v,give,take),(bundle([3]),))
        self.assertEqual(payment_options(v,bundle([0,0]),take),())

    def fixture(self,hand=(2,0,2,2,2),want=(1,)):
        g=Game(543)
        g.phase="main";g.turn=16
        g.buildings[0]=(0,1)
        g.transfer(None,0,hand)
        g.transfer(None,1,bundle(want))
        offer=Action("offer",(1,bundle([0]),bundle(want)))
        mock=SimpleNamespace(last_certificate=(),last_winning_quote=(),
                             rival_terms=lambda *a:(.45,.01),own_value=lambda *a:1.)
        return g,offer,mock

    def test_legal_pair_same_target_same_request_and_no_price_drop(self):
        g,base,mock=self.fixture()
        with patch("planning_tender_option.option_value",side_effect=lambda hand,*a:hand[0]):
            choices=menu(mock,g.view(),base,False,-1,.3,"all")
        self.assertGreaterEqual(len(choices),1)
        for a,*_ in choices:
            g.validate(a)
            self.assertEqual(a.args[0],base.args[0])
            self.assertEqual(a.args[2],base.args[2])
            self.assertEqual(sum(a.args[1]),1)
        self.assertEqual(menu(mock,g.view(),base,True,-1,.3,"all"),())
        self.assertEqual(menu(mock,g.view(),base,False,g.turn,.3,"all"),())
        self.assertEqual(menu(mock,g.view(),base,False,-1,.3,"premium"),())

    def test_existing_funded_city_survives_payment_swap(self):
        g,base,mock=self.fixture((2,0,0,2,2),(4,))
        with patch("planning_tender_option.option_value",side_effect=lambda hand,*a:hand[0]):
            self.assertEqual(menu(mock,g.view(),base,False,-1,.3,"all"),())

    def test_loader_and_limits(self):
        c=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        self.assertEqual(type(policy(8,0,c)).__name__,"WinningOfferBot")
        b=policy(8,0,{**c,"architecture":ARCH,"tender_option":SETTINGS})
        self.assertEqual(type(b).__name__,"TenderBot")
        self.assertEqual(b.finish[-1],c["commit_finish"]["budget"])
        for k,v in (("floor",float("nan")),("closure",9.),("focus",True),("scope","counter")):
            with self.assertRaises(ValueError):
                configure({**SETTINGS,k:v})


if __name__=="__main__":unittest.main()
