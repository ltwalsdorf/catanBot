import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_discard_project_recovery import capture,fit,metrics,safer


class DiscardProjectRecoveryTest(unittest.TestCase):
    def test_preserve_funded_build_and_max_score(self):
        road,end,city=Action("road",(0,)),Action("end"),Action("city",(0,))
        v=SimpleNamespace(scores=(5,4,5,7),seat=0,phase="main",offer=None,actions=[road,end,city])
        bot=SimpleNamespace(score=lambda _,a:1 if a==road else 0)
        self.assertIsNone(safer(bot,v,road,city))
        v.actions=[road,end]
        with patch("train_discard_project_recovery.legal_goal",return_value=True), patch(
            "train_discard_project_recovery.gap",side_effect=lambda _,a,m:3 if a==road else 2):
            self.assertEqual(safer(bot,v,road,city),(end,3,2))
        v.scores=(9,4,5,7)
        self.assertIsNone(safer(bot,v,road,city))
        self.assertIsNone(capture(bot,v,road,0,None))

    def test_rank_separates_single_and_persistent_recovery(self):
        row=dict(strict=False,position=dict(x=[1]+[0]*12),
                 outcomes=[[[0,0,0,41],[0,0,0,42],[1,1,1,43]]]*5)
        result=metrics([row],fit([row]))["0"]
        self.assertEqual((result["single"],result["persist"],result["rank"]),(0,5,5))
        self.assertEqual((result["single_next_edit"],result["rank_next_edit"]),(0,5))
