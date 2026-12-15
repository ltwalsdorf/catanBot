from copy import deepcopy
import json
from pathlib import Path
import unittest
from train_trade_factorial import population, selection


class TradeFactorialTests(unittest.TestCase):
    def test_independent_components_preserve_winning_certificates(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        snapshot=deepcopy(c)
        candidates=population(c)
        self.assertEqual(c,snapshot)
        self.assertEqual(candidates["combined"]["trade_premium"],candidates["premium"]["trade_premium"])
        self.assertEqual(candidates["combined"]["trade_defense"],candidates["guard"]["trade_defense"])
        self.assertEqual(candidates["guard"]["trade_premium"],c["trade_premium"])
        self.assertEqual(candidates["premium"]["trade_defense"],c["trade_defense"])
        for d in candidates.values():
            self.assertEqual(d["commit_finish"],c["commit_finish"])
            self.assertEqual(d["winning_offer"],c["winning_offer"])
            self.assertEqual(d["parameters"],c["parameters"])

    def test_joint_arm_must_beat_both_components(self):
        def panel(n):
            return {key:[(0,v,100,0,0)] for key,v in
                    zip(("incumbent","premium","guard","combined"),(33,40,34,n))}
        self.assertFalse(selection([panel(40)]*3)["combined"]["eligible"])
        self.assertTrue(selection([panel(42)]*3)["combined"]["eligible"])
        self.assertFalse(selection([panel(55),panel(48),panel(26)])["combined"]["eligible"])
