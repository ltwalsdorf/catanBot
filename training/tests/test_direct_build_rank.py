"""Ensure the new collector includes real construction, not indirect goals."""
import unittest
from types import SimpleNamespace
import training
from simulator import Action
from train_direct_build_rank import propose,pass_diagnostic


class Bot:
    def __init__(self,values):
        self.values=values
    def score(self,v,a):
        return self.values[a]


class DirectBuildTests(unittest.TestCase):
    def test_real_target_in_menu(self):
        a=Action("bank",(0,1))
        b=Action("city",(3,))
        c=Action("road",(4,))
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=(4,4,5,6),actions=(a,b,c))
        bot=Bot({a:3,b:2,c:5})
        self.assertEqual(propose(bot,v,a,"city"),(b,-1))
        self.assertIsNone(propose(bot,v,a,"settlement"))
        self.assertEqual(propose(bot,v,b,"city"),(c,3))
        v.actions=(a,c)
        self.assertIsNone(propose(bot,v,a,"city"))

    def test_protects_generated_win_scores_and_late_positions(self):
        a=Action("road",(2,))
        b=Action("settlement",(8,))
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=(4,4,5,6),actions=(a,b))
        bot=Bot({a:101,b:2})
        self.assertIsNone(propose(bot,v,b,"settlement"))
        v.scores=(4,4,9,6)
        self.assertIsNone(propose(None,v,a,"settlement"))

    def test_gain_must_clear_always_build(self):
        h=dict(edits=8,rank_net=3,versus_always_build=-1)
        self.assertFalse(pass_diagnostic({"ordinary":{"halves":[h,h]}}))
        h["versus_always_build"]=0
        self.assertTrue(pass_diagnostic({"ordinary":{"halves":[h,h]}}))


if __name__=="__main__":
    unittest.main()
