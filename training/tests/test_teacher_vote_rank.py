import unittest
from simulator import Action
from train_teacher_vote_rank import match_budget,signed_vote


class TeacherVoteRankTests(unittest.TestCase):
    def test_votes_distinguish_exact_and_family(self):
        a,b=Action("end"),Action("road",(2,))
        self.assertEqual(signed_vote(a,a,b),[-1,-1])
        self.assertEqual(signed_vote(b,a,b),[1,1])
        self.assertEqual(signed_vote(Action("road",(3,)),a,b),[0,1])
        self.assertEqual(signed_vote(Action("buy"),a,b),[0,0])
        self.assertEqual(signed_vote(None,a,b),[0,0])

    def test_edit_budget_matches_category_before_overall_rank(self):
        pairs=[("end","buy"),("end","bank"),("road","end"),("bank","end"),("buy","bank")]
        ps=[{"actions":[[a,[]],[b,[]]]} for a,b in pairs]
        self.assertEqual(match_budget(ps,[0.,1.,.2,.9,2.],{0,2}),{1,3})
        self.assertEqual(match_budget(ps,[0.,1.,.2,.9,2.],set()),set())
