import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_road_loss_recovery import capture,fit,metrics,road_candidate


class RoadLossRecoveryTest(unittest.TestCase):
    def test_recovery_must_extend_and_approach_threshold(self):
        v=SimpleNamespace(seat=1,roads=(None,None),buildings=())
        m=Action("road",(0,))
        with patch("train_road_loss_recovery.longest_road",return_value=5) as r:
            self.assertEqual(road_candidate(v,m,4,6),5)
            self.assertEqual(road_candidate(v,m,5,6),0)
            self.assertEqual(road_candidate(v,m,4,7),0)
            self.assertEqual(r.call_args.args[1],[1,None])

    def test_recent_loss_context_and_paired_controls(self):
        road,end=Action("road",(0,)),Action("end")
        v=SimpleNamespace(seat=1,roads=(None,None),buildings=(),scores=(8,7,5,3),
                          hand=(1,1,2,0,0),actions=(road,end),phase="main",offer=None,
                          road_award=0,turn=30)
        bot=SimpleNamespace(score=lambda _,a: 1 if a==road else 0)
        with patch("train_road_loss_recovery.longest_road",side_effect=[6,5,0,0,6]):
            p=capture(bot,v,road,24,28)
        self.assertEqual(p["threshold"],7)
        self.assertEqual(p["actions"],[["road",[0]],["end",[]]])
        self.assertIsNone(capture(bot,v,road,24,25))
        rows=[dict(strict=False,position=p,outcomes=[[[0,1,1,40],[1,0,0,40]]]*5)]
        m=fit(rows)
        stats=metrics(rows,m)["0"]
        self.assertEqual((stats["rank"],stats["reclaim"],stats["pivot"]),(5,0,5))
        self.assertEqual((stats["anchor_regained"],stats["rank_regained"]),(5,0))

    def test_vacant_award_still_requires_beating_tied_rivals(self):
        road,end=Action("road",(0,)),Action("end")
        v=SimpleNamespace(seat=1,roads=(None,None),buildings=(),scores=(8,7,5,3),
                          hand=(1,1,2,0,0),actions=(road,end),phase="main",offer=None,
                          road_award=None,turn=30)
        bot=SimpleNamespace(score=lambda _,a: 1 if a==road else 0)
        with patch("train_road_loss_recovery.longest_road",side_effect=[6,4,6,0,5]):
            self.assertIsNone(capture(bot,v,road,24,28))
