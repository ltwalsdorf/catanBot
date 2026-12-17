"""Tests for one-move boundaries and the frozen ranker audit."""
import unittest
from types import SimpleNamespace
import training
from train_expert_disagreement import NAMES, candidates, fit, outcomes, passes, predict
from simulator import Action


class ExpertDisagreementTests(unittest.TestCase):
    def test_accepts_two_distinct_legal_paid_actions_only(self):
        a,b,c=Action("road",(2,)),Action("road",(3,)),Action("buy")
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=[3,3,4,8],actions=(a,b))
        self.assertTrue(candidates(v,a,b))
        self.assertFalse(candidates(v,a,c))
        self.assertFalse(candidates(v,a,a))
        v.actions+=(Action("end"),)
        self.assertFalse(candidates(v,a,Action("end")))
        v.scores[-1]=9
        self.assertFalse(candidates(v,a,b))
        v.scores[-1]=8
        v.offer=object()
        self.assertFalse(candidates(v,a,b))

    def test_audit_keeps_tape_halves_separate(self):
        x=[0.]*len(NAMES)
        p=dict(x=x,actions=[["buy",[]],["road",[2]]],
               rollouts=[[[0,50],[1,50]]]*3+[[[1,50],[0,50]]]*3)
        r=dict(position=p,eligible=1)
        model=fit([dict(position=dict(p,rollouts=p["rollouts"][:3]))])
        self.assertGreater(predict(model,x),0.02)
        result=outcomes([r]*8,model)
        self.assertEqual([h["rank_net"] for h in result["halves"]],[24,-24])
        self.assertFalse(passes(dict(ordinary=result,strict=result)))

    def test_no_data_defaults_to_incumbent(self):
        self.assertEqual(predict(fit([]),[0.]*len(NAMES)),0)


if __name__=="__main__":
    unittest.main()
