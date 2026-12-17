import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
from simulator import Action
import train_adaptive_objective_rank as t


class AdaptiveObjectiveTest(unittest.TestCase):
    def setUp(self):
        self.anchor=Action("end")
        self.buy=Action("buy")
        self.v=SimpleNamespace(phase="main",offer=None,scores=(3,4,5,6),seat=0,
                              turn=8,hand=(0,0,1,1,1),actions=(self.anchor,self.buy))

    def test_scores_use_only_known_afterstate_before_random_draw(self):
        x=[0.]*len(t.STATE)
        x[t.STATE.index("score")]=3
        b=SimpleNamespace(score=lambda v,a:0.)
        with patch.object(t,"initial",return_value=None),patch.object(t,"pay",return_value=None),patch.object(t,"state",return_value=x):
            out=t.alternatives(b,self.v,self.anchor,t.DIRECTIONS)
        self.assertEqual(out["reserve"][0],self.buy)

    def test_trade_prompt_and_closeout_are_protected(self):
        self.v.offer=True
        self.assertFalse(t.allowed(self.v,self.anchor))
        self.v.offer=None
        self.v.scores=(3,4,5,9)
        self.assertFalse(t.allowed(self.v,self.anchor))

    def test_source_action_has_to_be_actual_legal_choice(self):
        self.assertFalse(t.allowed(self.v,Action("road",(5,))))
