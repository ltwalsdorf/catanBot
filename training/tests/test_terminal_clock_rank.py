import unittest

import train_terminal_clock_rank as job


class TerminalClockRankTest(unittest.TestCase):
    def test_prefers_early_wins_and_late_losses_without_swapping_results(self):
        self.assertGreater(job.utility(1,23,23),job.utility(1,55,23))
        self.assertGreater(job.utility(0,55,23),job.utility(0,23,23))
        self.assertGreater(job.utility(1,9999,23),job.utility(0,23,23))
        with self.assertRaises(ValueError):
            job.utility(1,22,23)

    def test_win_only_head_ignores_latency_when_terminal_status_matches(self):
        r=dict(position=dict(x=[0.]*8,turn=20,rollouts=[[[1,40],[1,24]]]))
        heads=job.fit_heads([r])
        self.assertEqual(heads["win"]["weights"][0],0)
        self.assertGreater(heads["clock"]["weights"][0],0)
        self.assertEqual(r["position"]["rollouts"][0][1],[1,24])
