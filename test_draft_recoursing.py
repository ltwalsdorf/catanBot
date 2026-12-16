import json
from pathlib import Path
from unittest import TestCase,mock

import planning_draft_recoursing as draft
from simulator import Game
from train_draft_recoursing import candidates


class DraftRecourseTests(TestCase):
    def test_deviating_pick_replaces_instead_of_adding_extra_settlement(self):
        with mock.patch.object(draft,"BLOCK",(1,2,4,8)), \
            mock.patch.object(draft,"proxy_order",return_value=(0,1,2,3)):
            ranked=((0,10.),(1,9.),(2,8.),(3,7.))
            self.assertEqual(draft.fallback((),15,[None]*4,(1,),0,ranked,False),(9.,8.))
            self.assertEqual(draft.fallback((),15,[None]*4,(1,),0,ranked,True),(9.,10.))
            self.assertEqual(draft.fallback((),15,[None]*4,(1,2),0,ranked,True),(8.,8.))

    def test_successive_turns_respond_to_alternative_occupied_neighborhoods(self):
        def order(_profiles,owner,_style):
            return (3,2,1,0) if owner==1 else (0,1,2,3)
        with mock.patch.object(draft,"BLOCK",(1,2,4,8)),mock.patch.object(draft,"proxy_order",side_effect=order):
            self.assertEqual(draft.rollout((),15,[None]*4,(1,1),0),(12,1))
            self.assertEqual(draft.rollout((),15,[None]*4,(1,1),0,1),(5,1))

    def test_policy_is_legal_and_only_first_pick_with_rivals(self):
        base=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg=candidates(base)["weight-2.2-dynamic"]
        for seat in range(4):
            b=draft.policy(42,seat,cfg)
            g=Game(17283)
            for _ in range(seat*2):
                g.step(g.legal_actions()[0])
            v=g.view()
            self.assertIn(b.choose(v),v.actions)
            self.assertEqual(b.recourse_info is None,seat==3)
            g.step(g.legal_actions()[0])
            self.assertIn(b.choose(g.view()),g.legal_actions())
            self.assertIsNone(b.recourse_info)

    def test_config_validation(self):
        for c in ({},{"recourse":"yes","weight":3},{"recourse":True,"weight":4},
                  {"recourse":False,"weight":float("nan")}):
            with self.assertRaises(ValueError):draft.settings(c)
