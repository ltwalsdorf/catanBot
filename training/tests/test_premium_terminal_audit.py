import unittest

import training  # Expose grouped source directories.
from audit_premium_terminal import summary


class TerminalAuditTests(unittest.TestCase):
    def test_summary_pairs_same_states_and_does_not_inflate_closures(self):
        a=[(1,1,1,0,0,1,30)]*4+[(0,0,0,0,0,0,36)]*4
        b=[(0,1,1,1,1,2,31)]*4+[(1,1,1,1,1,3,29)]*4
        rows=[dict(seed=1,menu=dict(arms=dict(incumbent=dict(labels=a),premium=dict(labels=b))))]
        out=summary(rows,"incumbent")
        self.assertEqual(out["pairs"],8)
        self.assertEqual(out["premium_exact_positions"],1)
        self.assertEqual(out["tape_halves"],[-1,1])
        self.assertEqual(out["paired_win_delta"],0)
        self.assertEqual(summary(rows,"reject")["cases"],0)
