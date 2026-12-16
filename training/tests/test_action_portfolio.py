import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from planning_action_portfolio import ActionPortfolioBot,configure,policy
from planning_purchase_choice import FEATURES
from planning_robber_clock import RobberClockBot
from planning_winning_offer import WinningOfferBot
from simulator import Action
from train_action_portfolio import components,population


class ActionPortfolioTests(unittest.TestCase):
    def setUp(self):
        src=(Path(__file__).resolve().parents[2] / 'experiments')/"challengers/076/challenger-76-draft-growth.json"
        self.base=json.loads(src.read_text())["incumbent_config"]
        self.parts=components()

    def test_frozen_component_matrix(self):
        cfg=dict(population(self.base,self.parts))
        self.assertEqual(len(cfg),7)
        for name,c in cfg.items():
            self.assertEqual(self.base["winning_offer"],c["winning_offer"])
            self.assertEqual(self.base["commit_finish"],c["commit_finish"])
            self.assertEqual(self.base["trade_premium"],c["trade_premium"])
        for key in ("clock-only","purchase-only","all-heads"):
            self.assertIsInstance(policy(0,0,cfg[key]),ActionPortfolioBot)
        self.assertEqual(cfg["all-heads"]["action_portfolio"]["clock"],self.parts["clock"]["robber_clock"])
        self.assertEqual(cfg["all-heads"]["action_portfolio"]["purchase"],self.parts["purchase"]["purchase_choice"])
        self.assertEqual(cfg["all-heads"]["snake"],self.parts["growth"]["snake"])

    def test_protected_state_cannot_be_intercepted_by_either_head(self):
        cfg=dict(population(self.base,self.parts))["all-heads"]
        both=policy(0,0,cfg)
        a=Action("city",(3,))
        both.cert_queue=(a,);both.cert_turn=12
        v=SimpleNamespace(phase="main",turn=12,actions=(a,),offer=None)
        with patch.object(WinningOfferBot,"choose",return_value=a),patch("planning_action_portfolio.menu") as menu:
            both.last_certificate=both.last_winning_quote=()
            self.assertEqual(both.choose(v),a)
            menu.assert_not_called()
        with self.assertRaises(ValueError):configure({"clock":None,"purchase":None})
