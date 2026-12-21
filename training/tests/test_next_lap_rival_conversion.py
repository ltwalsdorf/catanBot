import unittest
from unittest.mock import patch
from types import SimpleNamespace

import train_next_lap_rival_conversion as job


class RivalConversionTest(unittest.TestCase):
    def test_uses_public_points_and_ignores_nonleading_rival(self):
        scores=(6, 8, 7, 9)
        g=SimpleNamespace(winner=None, score=lambda seat: scores[seat])
        self.assertEqual(job.conversion(g,[1,2],8),0)
        self.assertEqual(job.conversion(g,[1,3],8),1)

    def test_leader_hidden_point_victory_is_observed_only_after_win(self):
        g=SimpleNamespace(winner=2, score=lambda seat: 8)
        self.assertEqual(job.conversion(g,[1,2],8),1)
        self.assertEqual(job.conversion(g,[1,3],8),0)

    def test_auxiliary_keeps_terminal_control_and_can_change_target(self):
        row={"position":{"x":[1.],"rollouts":[[[0,50,1],[0,50,0]]]}}
        with patch.object(job,"fit",side_effect=lambda data:data):
            result=job.fit_heads([row])
        self.assertEqual(result["base"],[row])
        self.assertEqual(result["augmented"][0]["position"]["rollouts"][0][0][0],-.25)
        self.assertEqual(result["augmented"][0]["position"]["rollouts"][0][1][0],0)
