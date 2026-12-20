from types import SimpleNamespace
import unittest
from unittest.mock import patch

import train_frontier_next_lap as job


class FrontierNextLapTest(unittest.TestCase):
    def test_keeps_claimed_or_open_original_targets_only(self):
        g=SimpleNamespace(buildings=[(0,1),None,(1,1),None])
        with patch.object(job,"sites",return_value={1,3}):
            self.assertEqual(job.surviving(g,0,{0,1,2},[5,4,14,15]),5)
            self.assertEqual(job.surviving(g,0,{2},[5,4,14,15]),0)

    def test_early_terminal_triplet_is_censored_not_counted_as_zero(self):
        good=[[0,23,0],[0,22,7],[1,21,10]]
        early=[[1,23,None],[1,24,15],[1,22,8]]
        m=job.mechanism([dict(strict=False,position={"rollouts":[good,early]})])
        self.assertEqual(m["0"]["censored_triplets"],1)
        self.assertEqual(m["0"]["complete_triplets"],1)
        self.assertEqual(m["0"]["anchor_had_site"],0)
        self.assertEqual(m["0"]["reserve_total_pips"],10)
