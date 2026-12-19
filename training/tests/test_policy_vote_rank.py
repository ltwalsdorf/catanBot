import unittest

from simulator import Action
from train_policy_vote_rank import proposal, schedule


class PolicyVoteTests(unittest.TestCase):
    def test_literal_consensus_and_legal_solo_vote(self):
        a = Action("end")
        b = Action("road", (1,))
        c = Action("road", (2,))
        self.assertEqual(proposal(a,(b,b),[b,c]), ("both", b))
        self.assertEqual(proposal(a,(b,a),[b,c]), ("predecessor", b))
        self.assertEqual(proposal(a,(a,c),[b,c]), ("frozen", c))
        self.assertIsNone(proposal(a,(b,c),[b,c]))
        self.assertIsNone(proposal(a,(b,b),[c]))
        self.assertIsNone(proposal(a,(a,a),[b,c]))

    def test_repeated_seats_cannot_fill_board_coverage(self):
        data=[dict(seed=1,strict=b,seat=i%4,order=0,position=dict(tag=k))
              for b in (False, True) for k in ("both","predecessor","frozen") for i in range(10)]
        counts, rows=schedule(data,"hold")
        self.assertEqual(len(counts),6)
        self.assertFalse(rows)
