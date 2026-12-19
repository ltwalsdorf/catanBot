import unittest
from unittest.mock import patch

from audit_frozen_road_router import is_replicated,load_panel,paired_intervals


class FrozenRoadRouterTest(unittest.TestCase):
    def test_source_checkpoint_matches_and_does_not_overlap(self):
        model,source=load_panel()
        self.assertEqual(len(model["weights"]),22)
        self.assertEqual(source["seed"],41947000)

    def test_gate_rejects_either_opponent_style_and_unreliable_win_difference(self):
        good=dict(games=100,router=58,router_edited_games=32,anchor=50,port=50,
                  production=50,constant=50,shuffled_95pct=55)
        ci=dict(pooled=dict(lower=.01))
        self.assertTrue(is_replicated({"0":good,"1":good},ci))
        self.assertFalse(is_replicated({"0":good,"1":{**good,"shuffled_95pct":57}},ci))
        self.assertFalse(is_replicated({"0":good,"1":good},{"pooled":{"lower":0.}}))
        self.assertFalse(is_replicated({"0":good,"1":{**good,"router_edited_games":11}},ci))

    def test_clustered_estimate_preserves_complete_seat_rotations(self):
        rows=[dict(seed=seed,strict=style,outcomes=[[0,0,1],
                  [int(seed==1),1,1],[0,0,1]]) for seed in (1,2)
              for style in (False,True) for seat in range(4)]
        with patch("audit_frozen_road_router.source.assign",return_value=[1]*len(rows)):
            for result in paired_intervals(rows,None).values():
                self.assertEqual(result,{"gain":.5,"lower":0.,"upper":1.})
