import json
from pathlib import Path
import unittest
from dataclasses import replace
from types import SimpleNamespace

from planning_port_bridge import ARCH,bridge_terms,quotes,configure,policy
from simulator import Action, Game, bundle
from board import EDGES

CFG=dict(max_rate=2,afford=.15,demand=.05,ideal=.01,allow_premium=True)
ROOT=Path(__file__).resolve().parents[2]


class PortBridgeTests(unittest.TestCase):
    def fixture(self, ours=(0,1,1,2,2)):
        g=Game(88)
        g.phase="main";g.turn=12
        g.board=replace(g.board,ports=((0,2,2),))
        g.buildings[0]=(0,1);g.buildings[25]=(1,1)
        g.transfer(None,0,ours)
        g.transfer(None,1,(1,0,2,2,3))
        return g

    def test_chain_does_not_fund_direct_city(self):
        g=self.fixture()
        v=g.view();_,opts=bridge_terms(v,2,True)
        pay=bundle([1]);pivot=bundle([2])
        row=next(row for row in opts if row[:2]==(pay,pivot))
        a=Action("offer",(1,pay,pivot))
        g.step(a)
        g.step(Action("accept"));g.step(Action("confirm"))
        self.assertNotIn(Action("city",(0,)),g.legal_actions())
        g.step(row[2]);g.step(Action("city",(0,)));g.check_invariants()

    def test_existing_bank_build_protected_and_rate_limit(self):
        g=self.fixture((0,1,2,2,2))
        self.assertEqual(bridge_terms(g.view(),2,True),())
        g=self.fixture((0,1,0,2,2))
        _,good=bridge_terms(g.view(),2,True)
        _,none=bridge_terms(g.view(),2,False)
        self.assertTrue(good)
        self.assertFalse(none)

    def test_quote_passes_but_considered_argument_is_not_novel(self):
        g=self.fixture()
        g.roads[next(e for e,(i,j) in enumerate(EDGES) if g.site_open(i) and g.site_open(j))]=1
        v=g.view()
        b=SimpleNamespace(bridge=configure(CFG),beliefs=lambda i:{(1,0,2,2,3):1.},
                          score=lambda v,m:1.)
        all_=quotes(b,v,set())
        self.assertTrue(all_)
        a=all_[0][1]
        self.assertNotIn(a,{x[1] for x in quotes(b,v,{a})})
        g.validate(a)

    def test_suspicious_config_refused_and_certificates_frozen(self):
        c=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        b=policy(5,0,{**c,"architecture":ARCH,"port_bridge":CFG})
        self.assertEqual(b.finish,policy(5,0,c).finish)
        self.assertEqual(b.max_pay,c["winning_offer"]["max_pay"])
        with self.assertRaises(ValueError):configure({**CFG,"max_rate":1})


if __name__=="__main__":unittest.main()
