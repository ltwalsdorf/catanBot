import json
from pathlib import Path
import unittest

from train_scope_factorial import candidates,model,rank


class ScopeFactorialTests(unittest.TestCase):
    def setUp(self):
        self.live=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())

    def test_factorial_unique_and_proofs_unchanged(self):
        m=candidates(self.live)
        self.assertEqual(len(m),8)
        self.assertEqual(len({json.dumps(x,sort_keys=True) for x in m.values()}),8)
        for cfg in m.values():
            for k in ("commit_finish","winning_offer","trade_defense","architecture"):
                self.assertEqual(cfg[k],self.live[k])

    def test_wrong_axis_rejected(self):
        with self.assertRaises(ValueError):model(self.live,(0,1,1))

    def test_stability_rejects_bad_half_even_with_positive_overall(self):
        old=[[i,1,4,0,6] for i in range(24)]
        better=[[i,2 if i//6%2 else 0,4,0,6] for i in range(24)]
        better[1][1]=2
        a=rank({"incumbent":old,"candidate":better},{"incumbent":old,"candidate":old},["candidate"])
        self.assertGreater(a["candidate"]["ordinary"]["gain"],0)
        self.assertFalse(a["candidate"]["eligible"])
