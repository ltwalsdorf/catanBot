import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from planning_trade_joint_budget import ARCH,goals,policy,settings,value
from simulator import COSTS


class TradeJointBudgetTest(unittest.TestCase):
    def test_one_dev_recipe_cannot_fund_two_purchases(self):
        pair=(("buy","buy"),)
        self.assertLess(value(COSTS["buy"],pair,True),value(COSTS["buy"],pair,False))
        full=tuple(2*x for x in COSTS["buy"])
        self.assertAlmostEqual(value(full,pair,True),value(full,pair,False))

    def test_duplicate_buys_require_deck_supply(self):
        def view(n):
            return SimpleNamespace(seat=0,buildings=(None,)*54,roads=(None,)*72,development_remaining=n)
        self.assertEqual(goals(view(1))[1],())
        self.assertEqual(goals(view(2))[1],(("buy","buy"),))

    def test_adjustment_skips_unpayable_and_late_proofs(self):
        c=json.loads(Path('docs/models/planning-robust-evolution-70.json').read_bytes())
        c.update(architecture=ARCH,trade_joint_budget={"joint":True,"weight":.9})
        b=policy(31,0,c)
        make=lambda score:SimpleNamespace(phase="main",scores=(score,4,4,4),seat=0,hand=(1,0,0,0,0))
        self.assertEqual(b.adjustment(make(8),(1,0,0,0,0),(0,0,1,0,0)),0.)
        self.assertEqual(b.adjustment(make(5),(2,0,0,0,0),(0,0,1,0,0)),0.)

    def test_rejects_non_boolean_joint(self):
        with self.assertRaises(ValueError):
            settings({"joint":1,"weight":.9})
