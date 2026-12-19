import unittest
from types import SimpleNamespace
from unittest.mock import patch
from simulator import Action
from train_rival_site_claim import capture, features, fit, metrics


class RivalSiteClaimTest(unittest.TestCase):
    def test_identity_only_added_to_conditioned_ranker(self):
        p = dict(gap=2,cards=8,distance=1,rival_points=4,name="graph")
        self.assertEqual(features(p,True),features(p,False)+[0,1,0])
        self.assertEqual(features({**p,"name":"frozen"},False),features(p,False))

    def test_metrics_uses_paired_control_and_tracks_rival_claim(self):
        position = dict(gap=1,cards=5,distance=2,rival_points=5,name="graph")
        data = [dict(position=position,strict=False,
                     outcomes=[[[0,1,1,50],[1,0,0,52]]]*5)]
        model = {"pooled":[-1,0,0,0,0],"conditioned":[1,0,0,0,0,0,0,0]}
        self.assertEqual(len(fit(data,True)),8)
        result = metrics(data,model)["0:all"]
        self.assertEqual((result["conditioned"],result["anchor"],result["pooled"]),(5,0,0))
        self.assertEqual((result["rival_claim"],result["rival_claim_alternative"]),(5,0))

    def test_rival_identity_respects_nonzero_focal_seat(self):
        anchor, alt = Action("settlement",(1,)), Action("settlement",(3,))
        v = SimpleNamespace(phase="main",turn=20,seat=1,
                            scores=[4,5,6,7],hand_sizes=[6,4,6,6],actions=[anchor,alt])
        bot = SimpleNamespace(score=lambda _,a: 10-a.args[0])
        with patch("train_rival_site_claim.NEIGHBORS",{3:[]}), patch(
                "train_rival_site_claim.accessible_rivals",
                side_effect=lambda _,site: {2:[site]} if site==3 else {}):
            result = capture(bot,v,anchor,{"order":0},14)
            self.assertEqual((result["name"],result["rival"],result["distance"]),("graph",2,1))
            v.scores[0]=9
            self.assertIsNone(capture(bot,v,anchor,{"order":0},14))
