from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_cashflow import leaf, payoff, reserve, settings
from simulator import Action,COSTS

class CashflowTests(TestCase):
    def test_seven_preserves_recipe_only_with_sufficient_slots(self):
        goals=((COSTS["city"],1.),)
        self.assertEqual(payoff((3,0,0,2,3),goals),1)
        self.assertLess(reserve((3,0,0,2,3),goals),1)
        self.assertEqual(reserve((4,0,0,2,3),goals),1)

    def test_buy_has_exact_cost_without_crediting_unknown_card(self):
        from dataclasses import dataclass
        @dataclass(frozen=True)
        class State:
            hand: tuple
            bank: tuple
        s=State((0,0,1,2,3),(19,19,18,17,16))
        t=leaf(SimpleNamespace(),s,Action("buy"))
        self.assertEqual(t,State((0,0,0,1,2),(19,19,19,18,17)))
        self.assertIs(leaf(SimpleNamespace(),s,Action("end")),s)
        with self.assertRaises(ValueError):
            settings({"mode":"unknown"})
