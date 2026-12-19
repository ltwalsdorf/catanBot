import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_road_goal_commitment import choices,eligible,follow


class RoadGoalCommitmentTest(unittest.TestCase):
    def test_protects_point_and_trade(self):
        a=Action("road",(0,))
        v=SimpleNamespace(phase="main",offer=None,scores=(3,4,4,3),
                          actions=(a,Action("settlement",(0,))))
        self.assertFalse(eligible(v,a))
        v.actions=(a,)
        self.assertTrue(eligible(v,a))
        v.offer=object()
        self.assertFalse(eligible(v,a))

    def test_commitment_respects_blocking_and_progress_relative_to_anchor(self):
        a,b=Action("road",(0,)),Action("road",(1,))
        v=SimpleNamespace(seat=0,roads=(None,None),buildings=())
        with patch("train_road_goal_commitment.choices", return_value=[(b,0.,{6:0,7:1})]), patch(
                "train_road_goal_commitment.reachable",return_value=((6,1),(7,1))), patch(
                "train_road_goal_commitment.settlement_site_open",return_value=True) as is_open:
            self.assertEqual(follow(None,v,a,6),b)
            self.assertEqual(follow(None,v,a,7),a)
            is_open.return_value=False
            self.assertEqual(follow(None,v,a,6),a)

    def test_choices_keep_road_award_and_never_touch_certified_anchor(self):
        a,b,c=(Action("road",(i,)) for i in range(3))
        v=SimpleNamespace(seat=0,roads=(None,)*3,road_award=None,buildings=(),actions=(a,b,c))
        bot=SimpleNamespace(score=lambda v,x:0)
        with patch("train_road_goal_commitment.award_after",
                   side_effect=lambda _,roads,award:0 if roads[1]==0 else None), patch(
                   "train_road_goal_commitment.reachable",return_value=((2,0),)):
            self.assertEqual(choices(bot,v,a),[(c,0,{2:0})])
            bot.score=lambda v,x:100
            self.assertEqual(choices(bot,v,a),[])
