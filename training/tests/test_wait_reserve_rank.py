from unittest import TestCase
from train_wait_reserve_rank import reserve, choice, select, passes

class WaitReserveRankTest(TestCase):
    def test_reserve_rewards_variety_and_penalizes_exposure(self):
        self.assertGreater(reserve([2,2,2,0,0]),reserve([6,0,0,0,0]))
        self.assertEqual(reserve([2,2,1,1,1]),7)
        self.assertEqual(reserve([3,2,1,1,1]),6)

    def test_query_model_scores_only_public_features(self):
        model={k:dict(center=[0.],scale=[1.],weights=[0.,1.])
               for k in ("score","reserve")}
        self.assertEqual(choice(dict(features=[[.03],[.05]],strict=True),model,0),0)
        self.assertEqual(choice(dict(features=[[.03],[.05]],strict=True),model,1),2)
        self.assertEqual(choice(dict(features=[[.03],[.05]],strict=False),model,1),2)

    def test_no_duplicate_board_quota(self):
        rows=[dict(seed=1,strict=b,seat=s,order=0,position={"stage":"early"})
              for b in (False,True) for s in range(36)]
        self.assertEqual(select(rows,"fit"),[])

    def test_win_gate_checks_both_halves(self):
        good=dict(reserve_edits=6,disagree=6,reserve=9,end=7,score=7,
                  always_score=6,always_reserve=7,reserve_first=0,reserve_second=2)
        self.assertTrue(passes({"0":good,"1":good}))
        self.assertFalse(passes({"0":good,"1":dict(good,reserve_first=-1)}))
